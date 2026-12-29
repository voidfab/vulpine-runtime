//! The carrier end to end on loopback, a fake mynah-asr stream in place of the server (no model).
//! `cargo test -p vulpine-mynah-stt-shim mynah_frames`.

use std::time::Duration;

use futures_util::{SinkExt as _, StreamExt as _};
use mynah_stt_shim::{
    mapper::MapperConfig,
    serve::{serve, ShimConfig},
};
use serde_json::{json, Value};
use tokio::{net::TcpListener, sync::mpsc, time::timeout};
use tokio_tungstenite::{
    accept_hdr_async, connect_async,
    tungstenite::{
        handshake::server::{Request, Response},
        Message,
    },
};

const WAIT: Duration = Duration::from_secs(5);

/// What the fake server saw: its request's path and query, then every frame (binary as its byte count).
#[derive(Debug)]
enum Seen {
    Uri(String),
    Audio(usize),
    Control(Value),
}

/// A mynah stream that answers the first audio with a delta and an `eou`, and a `finalize` with the tail and `done`,
/// in the order server/sched.c writes them.
async fn fake_mynah() -> (String, mpsc::UnboundedReceiver<Seen>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let (seen_tx, seen_rx) = mpsc::unbounded_channel();
    tokio::spawn(async move {
        let (stream, _) = listener.accept().await.unwrap();
        let uri_tx = seen_tx.clone();
        let mut ws = accept_hdr_async(stream, move |request: &Request, response: Response| {
            uri_tx.send(Seen::Uri(request.uri().to_string())).unwrap();
            Ok(response)
        })
        .await
        .unwrap();
        let mut answered = false;
        while let Some(Ok(message)) = ws.next().await {
            let replies = match message {
                Message::Binary(bytes) => {
                    seen_tx.send(Seen::Audio(bytes.len())).unwrap();
                    if answered {
                        continue;
                    }
                    answered = true;
                    vec![
                        json!({"type": "delta", "text": "Hello", "final": true, "lang": "en-US", "t0": 0, "t1": 0.64, "language": "en-US", "audio_seconds": 0.64, "seq": 0, "audio_s": 0.64, "lag_ms": 120}),
                        json!({"type": "eou", "t": 0.7, "seq": 1, "audio_s": 0.96, "lag_ms": 80}),
                    ]
                }
                Message::Text(text) => {
                    let control: Value = serde_json::from_str(&text).unwrap();
                    let finalize = control["type"] == "finalize";
                    seen_tx.send(Seen::Control(control)).unwrap();
                    if !finalize {
                        continue;
                    }
                    vec![
                        json!({"type": "delta", "text": " there.", "final": true, "lang": "en-US", "t0": 0.64, "t1": 1.12, "language": "en-US", "audio_seconds": 1.12, "seq": 2, "audio_s": 1.12, "lag_ms": 130}),
                        json!({"type": "done", "done": true, "lang": "en-US", "language": "en-US", "steps": 4, "deltas": 2, "lag_p50_ms": 128, "lag_max_ms": 130, "audio_seconds": 1.12, "seq": 3, "audio_s": 1.12, "lag_ms": 0}),
                    ]
                }
                _ => continue,
            };
            for reply in replies {
                ws.send(Message::Text(reply.to_string())).await.unwrap();
            }
        }
    });
    (format!("ws://{address}/v1/audio/stream"), seen_rx)
}

async fn next(seen: &mut mpsc::UnboundedReceiver<Seen>) -> Seen {
    timeout(WAIT, seen.recv()).await.unwrap().unwrap()
}

async fn shim(upstream: &str) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let config = ShimConfig::new(upstream, "en-US", MapperConfig::default()).unwrap();
    tokio::spawn(serve(listener, config));
    format!("ws://{address}/stt")
}

/// What the gateway does at connect (setlanguage, getstatus), then one 20 ms frame of f32le PCM at
/// 24 kHz; the worker wire answers as any worker does, and mynah got the f32le 16 kHz query, 320 samples of
/// audio, the `finalize`, and a `reset` for the gateway's `stop`.
#[tokio::test]
async fn mynah_frames_serve_bridges_one_utterance() {
    let (upstream, mut seen) = fake_mynah().await;
    let url = shim(&upstream).await;
    let (mut gateway, _) = timeout(WAIT, connect_async(url.as_str()))
        .await
        .unwrap()
        .unwrap();
    for control in [
        json!({"type": "setlanguage", "lang": "en"}),
        json!({"type": "getstatus"}),
    ] {
        gateway
            .send(Message::Text(control.to_string()))
            .await
            .unwrap();
    }
    let pcm: Vec<u8> = (0..480_u16)
        .flat_map(|i| (f32::from(i % 7) / 10.0).to_le_bytes())
        .collect();
    gateway.send(Message::Binary(pcm)).await.unwrap();

    let mut frames = Vec::new();
    while frames.len() < 5 {
        let Message::Text(text) = timeout(WAIT, gateway.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap()
        else {
            continue;
        };
        frames.push(serde_json::from_str::<Value>(&text).unwrap());
    }
    assert_eq!(
        frames,
        [
            json!({"type": "status", "message": "mynah stream ready"}),
            json!({"type": "status", "message": "speech start", "utteranceId": 1}),
            json!({"type": "interim", "text": "Hello", "utteranceId": 1}),
            json!({"type": "status", "message": "speech end", "utteranceId": 1}),
            json!({"type": "final", "text": "Hello there.", "utteranceId": 1}),
        ]
    );

    let Seen::Uri(uri) = next(&mut seen).await else {
        panic!("the request comes first");
    };
    assert_eq!(uri, "/v1/audio/stream?format=f32le&lang=en-US");
    assert!(
        matches!(next(&mut seen).await, Seen::Audio(1_280)),
        "320 f32le samples at 16 kHz"
    );
    assert!(
        matches!(next(&mut seen).await, Seen::Control(control) if control == json!({"type": "finalize"}))
    );

    gateway
        .send(Message::Text(json!({"type": "stop"}).to_string()))
        .await
        .unwrap();
    assert!(
        matches!(next(&mut seen).await, Seen::Control(control) if control == json!({"type": "reset"}))
    );
}

/// With mynah down (or full: it answers 503 before the upgrade), the shim refuses the gateway's handshake, so the
/// hardpoint's probe (open the worker wire within 5 s) fails and the fallback built-in carries the slot.
#[tokio::test]
async fn mynah_frames_serve_refuses_the_gateway_when_mynah_is_down() {
    let closed = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = closed.local_addr().unwrap();
    drop(closed);
    let url = shim(&format!("ws://{address}/v1/audio/stream")).await;
    let connected = timeout(WAIT, connect_async(url.as_str())).await.unwrap();
    assert!(connected.is_err(), "the handshake must fail");
}

/// The upstream stays on this machine, the shim owns `format=` and `rate=`, and the locale is a tag, not a query.
#[test]
fn mynah_frames_serve_config_rules() {
    let config = |upstream: &str, language: &str| {
        ShimConfig::new(upstream, language, MapperConfig::default())
    };
    assert_eq!(
        config("ws://127.0.0.1:8090/v1/audio/stream", "en-US")
            .unwrap()
            .upstream,
        "ws://127.0.0.1:8090/v1/audio/stream?format=f32le&lang=en-US"
    );
    assert_eq!(
        config(
            "ws://localhost:8090/v1/audio/stream?model=nemotron&lang=de-DE",
            "en-US"
        )
        .unwrap()
        .upstream,
        "ws://localhost:8090/v1/audio/stream?model=nemotron&lang=de-DE&format=f32le"
    );
    assert_eq!(
        config("ws://[::1]:8090/v1/audio/stream", "")
            .unwrap()
            .upstream,
        "ws://[::1]:8090/v1/audio/stream?format=f32le"
    );
    for (upstream, language) in [
        ("ws://203.0.113.20:8090/v1/audio/stream", "en-US"),
        ("wss://127.0.0.1:8090/v1/audio/stream", "en-US"),
        ("ws://127.0.0.1:8090/v1/audio/stream?rate=24000", "en-US"),
        ("ws://127.0.0.1:8090/v1/audio/stream?format=s16le", "en-US"),
        ("ws://127.0.0.1:8090/v1/audio/stream", "en&rate=8000"),
    ] {
        assert!(config(upstream, language).is_err(), "{upstream} {language}");
    }
}
