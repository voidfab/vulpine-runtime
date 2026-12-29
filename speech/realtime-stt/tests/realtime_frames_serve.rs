//! The carrier end to end on loopback, a fake Realtime server in place of speech.cpp (no model).
//! `cargo test -p vulpine-realtime-stt-shim realtime_frames`.

use std::time::Duration;

use futures_util::{SinkExt as _, StreamExt as _};
use realtime_stt_shim::{
    mapper::SessionConfig,
    serve::{serve, ShimConfig},
};
use serde_json::{json, Value};
use tokio::{net::TcpListener, sync::mpsc, time::timeout};
use tokio_tungstenite::{accept_async, connect_async, tungstenite::Message};

const WAIT: Duration = Duration::from_secs(5);

/// A Realtime server that records what it is sent and, after the first append, answers one utterance in speech.cpp's
/// order.
async fn fake_realtime() -> (String, mpsc::UnboundedReceiver<Value>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let (seen_tx, seen_rx) = mpsc::unbounded_channel();
    tokio::spawn(async move {
        let (stream, _) = listener.accept().await.unwrap();
        let mut ws = accept_async(stream).await.unwrap();
        ws.send(Message::Text(
            json!({"type": "session.created", "event_id": "event_1", "session": {}}).to_string(),
        ))
        .await
        .unwrap();
        let mut answered = false;
        while let Some(Ok(Message::Text(text))) = ws.next().await {
            let event: Value = serde_json::from_str(&text).unwrap();
            let append = event["type"] == "input_audio_buffer.append";
            seen_tx.send(event).unwrap();
            if append && !answered {
                answered = true;
                let item = "item_aa00000000000001";
                for event in [
                    json!({"type": "input_audio_buffer.speech_started", "audio_start_ms": 0, "item_id": item}),
                    json!({"type": "conversation.item.input_audio_transcription.delta", "item_id": item, "content_index": 0, "delta": "Hello"}),
                    json!({"type": "input_audio_buffer.speech_stopped", "audio_end_ms": 600, "item_id": item}),
                    json!({"type": "input_audio_buffer.committed", "previous_item_id": null, "item_id": item}),
                    json!({"type": "conversation.item.input_audio_transcription.completed", "item_id": item, "content_index": 0, "transcript": "Hello there."}),
                ] {
                    ws.send(Message::Text(event.to_string())).await.unwrap();
                }
            }
        }
    });
    (format!("ws://{address}/v1/realtime"), seen_rx)
}

async fn shim(upstream: &str) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let config = ShimConfig::new(upstream, SessionConfig::default()).unwrap();
    tokio::spawn(serve(listener, config));
    format!("ws://{address}/stt")
}

/// What the gateway does at connect (setlanguage, getstatus), then one frame of f32le PCM; the
/// worker wire answers as any worker does, and the server got the session.update and an s16 append.
#[tokio::test]
async fn realtime_frames_serve_bridges_one_utterance() {
    let (upstream, mut seen) = fake_realtime().await;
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
    let pcm: Vec<u8> = [0.5_f32, -0.25]
        .iter()
        .flat_map(|s| s.to_le_bytes())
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
    assert_eq!(frames[0]["type"], "status", "getstatus answered first");
    assert_eq!(
        frames[1..],
        [
            json!({"type": "status", "message": "speech start", "utteranceId": 1}),
            json!({"type": "interim", "text": "Hello", "utteranceId": 1}),
            json!({"type": "status", "message": "speech end", "utteranceId": 1}),
            json!({"type": "final", "text": "Hello there.", "utteranceId": 1}),
        ]
    );

    let update = timeout(WAIT, seen.recv()).await.unwrap().unwrap();
    assert_eq!(update["type"], "session.update");
    assert_eq!(
        update["session"]["audio"]["input"]["turn_detection"]["type"],
        "server_vad"
    );
    let append = timeout(WAIT, seen.recv()).await.unwrap().unwrap();
    assert_eq!(append["type"], "input_audio_buffer.append");
    // 0.5 and -0.25 are 16384 and -8192 as s16le.
    assert_eq!(append["audio"], "AEAA4A==");

    gateway
        .send(Message::Text(json!({"type": "stop"}).to_string()))
        .await
        .unwrap();
    let cleared = timeout(WAIT, seen.recv()).await.unwrap().unwrap();
    assert_eq!(cleared["type"], "input_audio_buffer.clear");
}

/// With the Realtime server down, the shim refuses the gateway's handshake, so the hardpoint's probe (open the worker
/// wire within 5 s) fails and the fallback built-in carries the slot.
#[tokio::test]
async fn realtime_frames_serve_refuses_the_gateway_when_the_server_is_down() {
    let closed = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = closed.local_addr().unwrap();
    drop(closed);
    let url = shim(&format!("ws://{address}/v1/realtime")).await;
    let connected = timeout(WAIT, connect_async(url.as_str())).await.unwrap();
    assert!(connected.is_err(), "the handshake must fail");
}

/// The upstream stays on this machine: a remote host is refused at start, a loopback one in any spelling is taken.
#[test]
fn realtime_frames_serve_takes_only_a_loopback_upstream() {
    for upstream in [
        "ws://127.0.0.1:8080/v1/realtime",
        "ws://localhost:8080/v1/realtime?intent=transcription",
        "ws://[::1]:8080/v1/realtime",
    ] {
        assert!(
            ShimConfig::new(upstream, SessionConfig::default()).is_ok(),
            "{upstream}"
        );
    }
    for upstream in [
        "ws://203.0.113.20:8080/v1/realtime",
        "wss://127.0.0.1:8080/v1/realtime",
        "http://127.0.0.1:8080/v1/realtime",
        "ws://example.com/v1/realtime",
    ] {
        assert!(
            ShimConfig::new(upstream, SessionConfig::default()).is_err(),
            "{upstream}"
        );
    }
}
