//! The shim against fixture OpenAI-speech servers on loopback.
//! `cargo test -p vulpine-openai-speech-shim --test speech_frames`. No model, nothing played: the fixtures write
//! made-up PCM bytes.

use std::{
    net::SocketAddr,
    sync::Arc,
    time::{Duration, Instant},
};

use openai_speech_shim::{
    config::{
        default_accepted_media_types, parse_hardpoint_toml, resolve_settings, validate_media_type,
        validate_media_types, validate_upstream_path, DEFAULT_UPSTREAM_PATH,
    },
    http::Upstream,
    serve::{serve, ShimConfig, SPEECH_PATH},
    wyoming::{read_event, Event},
};
use serde_json::{json, Value};
use tokio::{
    io::{AsyncBufReadExt as _, AsyncReadExt as _, AsyncWriteExt as _, BufReader},
    net::{
        tcp::{OwnedReadHalf, OwnedWriteHalf},
        TcpListener, TcpStream,
    },
    sync::mpsc,
    task::JoinHandle,
    time::timeout,
};

/// How long a test waits for the shim's next event before it calls the shim stuck.
const EVENT_WAIT: Duration = Duration::from_secs(3);
/// One 80 ms codec frame of s16le mono at 24 kHz (qwentts.cpp's first chunk).
const FRAME_BYTES: usize = 3840;

/// What a fixture server was asked.
#[derive(Debug)]
struct Asked {
    head: String,
    body: Value,
}

/// A fixture server's result, or a failure when it is still waiting (a shim that never asked it).
async fn finished<T>(server: JoinHandle<T>) -> T {
    timeout(2 * EVENT_WAIT, server)
        .await
        .expect("the fixture server never finished: the shim did not ask it, or did not hang up")
        .unwrap()
}

async fn fixture_listener() -> (TcpListener, u16) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    (listener, port)
}

/// Reads one request (head and `Content-Length` body) off `stream`.
async fn read_request(stream: &mut BufReader<TcpStream>) -> Asked {
    let mut head = String::new();
    loop {
        let mut line = String::new();
        stream.read_line(&mut line).await.unwrap();
        if line == "\r\n" || line.is_empty() {
            break;
        }
        head.push_str(&line);
    }
    let length: usize = head
        .lines()
        .find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.eq_ignore_ascii_case("content-length")
                .then(|| value.trim().parse().unwrap())
        })
        .expect("the shim sends Content-Length");
    let mut body = vec![0; length];
    stream.read_exact(&mut body).await.unwrap();
    Asked {
        head,
        body: serde_json::from_slice(&body).unwrap(),
    }
}

/// Accepts one connection and reads its request.
async fn accept(listener: &TcpListener) -> (BufReader<TcpStream>, Asked) {
    let (stream, _) = listener.accept().await.unwrap();
    let mut stream = BufReader::new(stream);
    let asked = read_request(&mut stream).await;
    (stream, asked)
}

const CHUNKED_HEAD: &[u8] =
    b"HTTP/1.1 200 OK\r\nContent-Type: audio/pcm\r\nTransfer-Encoding: chunked\r\nCache-Control: no-cache\r\n\r\n";

async fn write_chunk(stream: &mut BufReader<TcpStream>, bytes: &[u8]) {
    let mut out = format!("{:X}\r\n", bytes.len()).into_bytes();
    out.extend_from_slice(bytes);
    out.extend_from_slice(b"\r\n");
    stream.get_mut().write_all(&out).await.unwrap();
    stream.get_mut().flush().await.unwrap();
}

fn pcm(len: usize, seed: u8) -> Vec<u8> {
    (0..len)
        .map(|i| u8::try_from(i % 251).unwrap().wrapping_add(seed))
        .collect()
}

async fn start_shim(upstream_port: u16) -> SocketAddr {
    let config = ShimConfig {
        upstream: Upstream::parse(&format!("http://127.0.0.1:{upstream_port}")).unwrap(),
        upstream_path: SPEECH_PATH.to_string(),
        accepted_media_types: default_accepted_media_types(),
        rate: 24_000,
        voice: Some("alloy".to_string()),
        model: None,
        language: None,
        program: "fixture-speech".to_string(),
    };
    start_shim_with(config).await
}

async fn start_shim_with(config: ShimConfig) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(serve(listener, Arc::new(config)));
    address
}

/// The gateway's side of one render: a connection with `synthesize` sent.
struct Gateway {
    reader: BufReader<OwnedReadHalf>,
    writer: OwnedWriteHalf,
}

impl Gateway {
    async fn connect(shim: SocketAddr) -> Self {
        let (read_half, writer) = TcpStream::connect(shim).await.unwrap().into_split();
        Self {
            reader: BufReader::new(read_half),
            writer,
        }
    }

    async fn send(&mut self, event: Event) {
        self.writer.write_all(&event.encode()).await.unwrap();
    }

    async fn synthesize(shim: SocketAddr, data: Value) -> Self {
        let mut gateway = Self::connect(shim).await;
        gateway.send(Event::new("synthesize", Some(data))).await;
        gateway
    }

    async fn next(&mut self) -> Event {
        timeout(EVENT_WAIT, read_event(&mut self.reader))
            .await
            .expect("the shim sent nothing for 3 s")
            .unwrap()
            .expect("the shim closed the connection")
    }

    /// Every event up to and including `audio-stop` or `error`.
    async fn until_end(&mut self) -> Vec<Event> {
        let mut events = Vec::new();
        loop {
            let event = self.next().await;
            let end = matches!(event.kind.as_str(), "audio-stop" | "error");
            events.push(event);
            if end {
                return events;
            }
        }
    }
}

fn kinds(events: &[Event]) -> Vec<&str> {
    events.iter().map(|event| event.kind.as_str()).collect()
}

fn audio(events: &[Event]) -> Vec<u8> {
    events
        .iter()
        .filter(|event| event.kind == "audio-chunk")
        .flat_map(|event| event.payload.iter().copied())
        .collect()
}

/// A server that answers 0.5 s of PCM whole (preowned's shape) is re-framed as `audio-start`
/// (width 2), at least one `audio-chunk` and `audio-stop`, and is asked the way preowned wants to be asked.
#[tokio::test]
async fn speech_a_whole_buffer_reply_frames_as_start_chunks_and_stop() {
    let (listener, port) = fixture_listener().await;
    let half_second = pcm(24_000, 7);
    let sent = half_second.clone();
    let server = tokio::spawn(async move {
        let (mut stream, asked) = accept(&listener).await;
        let head = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: audio/pcm\r\nContent-Length: {}\r\n\r\n",
            sent.len()
        );
        stream.get_mut().write_all(head.as_bytes()).await.unwrap();
        stream.get_mut().write_all(&sent).await.unwrap();
        asked
    });
    let shim = start_shim(port).await;
    let mut gateway = Gateway::synthesize(shim, json!({ "text": "Hardpoint check." })).await;
    let events = gateway.until_end().await;

    let names = kinds(&events);
    assert_eq!(names.first(), Some(&"audio-start"), "{names:?}");
    assert_eq!(names.last(), Some(&"audio-stop"), "{names:?}");
    assert!(names.contains(&"audio-chunk"), "{names:?}");
    let start = &events[0].data;
    assert_eq!(
        (&start["rate"], &start["width"], &start["channels"]),
        (&json!(24_000), &json!(2), &json!(1))
    );
    assert_eq!(audio(&events), half_second, "every byte, in order");
    assert!(events.iter().all(|event| event.payload.len() % 2 == 0));

    let asked = finished(server).await;
    assert!(
        asked.head.starts_with("POST /v1/audio/speech HTTP/1.1\r\n"),
        "{}",
        asked.head
    );
    assert!(
        asked.head.contains(&format!("Host: 127.0.0.1:{port}\r\n")),
        "{}",
        asked.head
    );
    assert!(
        asked.head.contains("Content-Type: application/json\r\n"),
        "{}",
        asked.head
    );
    assert_eq!(
        asked.body,
        json!({ "input": "Hardpoint check.", "response_format": "pcm", "voice": "alloy" })
    );
}

/// Three chunks sent with gaps (qwentts.cpp's 1, 2 and 4 frame ramp) come out as three
/// `audio-chunk` events, each before the server sends the next, so all three arrive before the body ends.
#[tokio::test]
async fn speech_each_chunk_is_forwarded_the_moment_it_arrives() {
    let (listener, port) = fixture_listener().await;
    let chunks = [
        pcm(FRAME_BYTES, 1),
        pcm(2 * FRAME_BYTES, 2),
        pcm(4 * FRAME_BYTES, 3),
    ];
    let (go_tx, mut go_rx) = mpsc::channel::<()>(1);
    let sent = chunks.clone();
    let server = tokio::spawn(async move {
        let (mut stream, _) = accept(&listener).await;
        stream.get_mut().write_all(CHUNKED_HEAD).await.unwrap();
        for chunk in &sent {
            write_chunk(&mut stream, chunk).await;
            // The next chunk waits for the gateway to have this one: a shim that buffers never gets it.
            go_rx.recv().await.expect("the test hung up");
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        stream.get_mut().write_all(b"0\r\n\r\n").await.unwrap();
    });
    let shim = start_shim(port).await;
    let mut gateway = Gateway::synthesize(shim, json!({ "text": "Three chunks, please." })).await;
    assert_eq!(gateway.next().await.kind, "audio-start");
    for (index, chunk) in chunks.iter().enumerate() {
        let event = gateway.next().await;
        assert_eq!(event.kind, "audio-chunk", "event after chunk {index}");
        assert_eq!(
            &event.payload, chunk,
            "chunk {index} is forwarded whole and alone"
        );
        go_tx.send(()).await.unwrap();
    }
    assert_eq!(gateway.next().await.kind, "audio-stop");
    finished(server).await;
}

/// A chunk that ends on an odd byte carries that byte to the next `audio-chunk`; the voice `synthesize` names is
/// the one asked for.
#[tokio::test]
async fn speech_odd_chunk_boundaries_carry_to_the_next_chunk() {
    let (listener, port) = fixture_listener().await;
    let server = tokio::spawn(async move {
        let (mut stream, asked) = accept(&listener).await;
        stream.get_mut().write_all(CHUNKED_HEAD).await.unwrap();
        for chunk in [&b"abc"[..], b"defgh", b"ij"] {
            write_chunk(&mut stream, chunk).await;
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        stream.get_mut().write_all(b"0\r\n\r\n").await.unwrap();
        asked
    });
    let shim = start_shim(port).await;
    let mut gateway = Gateway::synthesize(
        shim,
        json!({ "text": "Odd.", "voice": { "name": "vivian" } }),
    )
    .await;
    let events = gateway.until_end().await;
    let payloads: Vec<&[u8]> = events
        .iter()
        .filter(|event| event.kind == "audio-chunk")
        .map(|event| event.payload.as_slice())
        .collect();
    assert_eq!(payloads, [&b"ab"[..], b"cdefgh", b"ij"]);
    assert_eq!(finished(server).await.body["voice"], json!("vivian"));
}

/// When the gateway goes away mid-render, the shim closes the HTTP stream (qwentts.cpp then stops generating).
#[tokio::test]
async fn speech_the_http_stream_closes_when_the_wyoming_peer_goes_away() {
    let (listener, port) = fixture_listener().await;
    let server = tokio::spawn(async move {
        let (mut stream, _) = accept(&listener).await;
        stream.get_mut().write_all(CHUNKED_HEAD).await.unwrap();
        write_chunk(&mut stream, &pcm(FRAME_BYTES, 9)).await;
        let mut rest = [0_u8; 64];
        let closed_at = Instant::now();
        let read = timeout(EVENT_WAIT, stream.read(&mut rest)).await;
        (read.map(|read| read.unwrap_or(0)), closed_at)
    });
    let shim = start_shim(port).await;
    let mut gateway =
        Gateway::synthesize(shim, json!({ "text": "A long reply nobody hears." })).await;
    assert_eq!(gateway.next().await.kind, "audio-start");
    assert_eq!(gateway.next().await.kind, "audio-chunk");
    drop(gateway);
    let (read, waited) = finished(server).await;
    assert_eq!(read.ok(), Some(0), "the shim closed the speech request");
    assert!(waited.elapsed() < EVENT_WAIT, "{:?}", waited.elapsed());
}

/// A server that drops the stream without its last chunk (a mid-stream failure) is an `error`, never `audio-stop`.
#[tokio::test]
async fn speech_a_stream_cut_mid_body_answers_error_not_stop() {
    let (listener, port) = fixture_listener().await;
    tokio::spawn(async move {
        let (mut stream, _) = accept(&listener).await;
        stream.get_mut().write_all(CHUNKED_HEAD).await.unwrap();
        write_chunk(&mut stream, &pcm(FRAME_BYTES, 4)).await;
    });
    let shim = start_shim(port).await;
    let mut gateway = Gateway::synthesize(shim, json!({ "text": "Cut short." })).await;
    let events = gateway.until_end().await;
    assert_eq!(kinds(&events), ["audio-start", "audio-chunk", "error"]);
    let words = events[2].data["text"].as_str().unwrap();
    assert!(words.contains("closed"), "{words}");
}

/// An error answer reaches the gateway as `error` with the server's own words, before any audio.
#[tokio::test]
async fn speech_an_upstream_refusal_answers_error_with_its_words() {
    let (listener, port) = fixture_listener().await;
    tokio::spawn(async move {
        let (mut stream, _) = accept(&listener).await;
        let body = r#"{"error":{"message":"Missing required parameter: 'voice'.","type":"invalid_request_error","param":"voice","code":null}}"#;
        let answer = format!(
            "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        stream.get_mut().write_all(answer.as_bytes()).await.unwrap();
    });
    let shim = start_shim(port).await;
    let mut gateway = Gateway::synthesize(shim, json!({ "text": "Refused." })).await;
    let events = gateway.until_end().await;
    assert_eq!(kinds(&events), ["error"]);
    let words = events[0].data["text"].as_str().unwrap();
    assert!(
        words.contains("400") && words.contains("Missing required parameter: 'voice'."),
        "{words}"
    );
}

/// A speech server that is down answers `error` at once, so the slot's probe fails and the fallback binds.
#[tokio::test]
async fn speech_an_upstream_that_is_down_answers_error() {
    let (listener, port) = fixture_listener().await;
    drop(listener);
    let shim = start_shim(port).await;
    let started = Instant::now();
    let mut gateway = Gateway::synthesize(shim, json!({ "text": "Anyone there?" })).await;
    let events = gateway.until_end().await;
    assert_eq!(kinds(&events), ["error"]);
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "{:?}",
        started.elapsed()
    );
}

/// `describe` answers `info` with one TTS program that does not take text in chunks, so the gateway speaks plainly.
#[tokio::test]
async fn speech_describe_answers_info_without_text_streaming() {
    let (_listener, port) = fixture_listener().await;
    let shim = start_shim(port).await;
    let mut gateway = Gateway::connect(shim).await;
    gateway.send(Event::new("describe", None)).await;
    let info = gateway.next().await;
    assert_eq!(info.kind, "info");
    let program = &info.data["tts"][0];
    assert_eq!(program["name"], json!("fixture-speech"));
    assert_eq!(program["supports_synthesize_streaming"], json!(false));
    assert_eq!(program["voices"][0]["name"], json!("alloy"));
}

/// The shim's frames for a 4-byte whole answer are the golden transcript.

#[tokio::test]
async fn speech_the_shims_frames_match_the_golden_transcript() {
    let golden = include_bytes!("fixtures/whole_buffer_abcd.wyoming");
    let mut reader = BufReader::new(&golden[..]);
    let mut want = Vec::new();
    while let Some(event) = read_event(&mut reader).await.unwrap() {
        want.push(event);
    }
    let (listener, port) = fixture_listener().await;
    tokio::spawn(async move {
        let (mut stream, _) = accept(&listener).await;
        let answer = b"HTTP/1.1 200 OK\r\nContent-Type: audio/pcm\r\nContent-Length: 4\r\n\r\nABCD";
        stream.get_mut().write_all(answer).await.unwrap();
    });
    let shim = start_shim(port).await;
    let mut gateway = Gateway::synthesize(shim, json!({ "text": "Hardpoint check." })).await;
    assert_eq!(gateway.until_end().await, want);
}

#[test]
fn speech_the_upstream_must_be_plain_http_on_loopback() {
    for url in [
        "http://127.0.0.1:8080",
        "http://localhost:8027/",
        "http://[::1]:8080/base",
        "http://127.0.0.1",
    ] {
        assert!(Upstream::parse(url).is_ok(), "{url}");
    }
    assert_eq!(
        Upstream::parse("http://[::1]:8080/base/")
            .unwrap()
            .display(),
        "http://[::1]:8080/base"
    );
    for url in [
        "https://127.0.0.1:8080",
        "ws://127.0.0.1:8080",
        "http://192.0.2.5:8080",
        "http://example.com:8080",
        "http://127.0.0.1:0",
        "http://:8080",
    ] {
        assert!(Upstream::parse(url).is_err(), "{url}");
    }
}

/// What the shim adds to first audio. The fixture writes one 80 ms frame the moment the
/// request lands, so the time from `synthesize` to the first `audio-chunk` is the shim's own cost (connect, POST,
/// the response head, the first chunk, re-framing) on this host. `--nocapture` prints it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn speech_first_chunk_ms_against_the_fixture() {
    const RENDERS: usize = 60;
    let (listener, port) = fixture_listener().await;
    tokio::spawn(async move {
        loop {
            let (mut stream, _) = accept(&listener).await;
            let mut answer = CHUNKED_HEAD.to_vec();
            answer.extend_from_slice(format!("{FRAME_BYTES:X}\r\n").as_bytes());
            answer.extend_from_slice(&pcm(FRAME_BYTES, 5));
            answer.extend_from_slice(b"\r\n0\r\n\r\n");
            stream.get_mut().write_all(&answer).await.unwrap();
        }
    });
    let shim = start_shim(port).await;
    let mut ms = Vec::with_capacity(RENDERS);
    for _ in 0..RENDERS {
        let mut gateway = Gateway::connect(shim).await;
        let sent = Instant::now();
        gateway
            .send(Event::new(
                "synthesize",
                Some(json!({ "text": "Hardpoint check." })),
            ))
            .await;
        loop {
            if gateway.next().await.kind == "audio-chunk" {
                break;
            }
        }
        ms.push(sent.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(gateway.until_end().await.last().unwrap().kind, "audio-stop");
    }
    ms.sort_by(f64::total_cmp);
    let rank = |p: usize| ms[(p * RENDERS).div_ceil(100) - 1];
    println!(
        "first-chunk ms over the fixture: n={RENDERS} min={:.3} p50={:.3} p90={:.3} max={:.3}",
        ms[0],
        rank(50),
        rank(90),
        ms[RENDERS - 1]
    );
    assert!(
        rank(90) < 250.0,
        "the shim's own cost is a few ms, not {:.1} ms",
        rank(90)
    );
}

/// A hardpoint declaring `[openai_speech]` with `/v1/tts/stream` and custom accepted media
/// types routes POSTs to `/v1/tts/stream`, sends those types in `Accept`, and accepts a matching response media type.
#[tokio::test]
async fn speech_configured_upstream_path_and_accepted_media_types_from_hardpoint() {
    let manifest = r#"
id = "qwen3-tts-stream"
slot = "tts"
contract = "hardpoint.tts >= 1.0, < 2"
provenance = "user"
transport = "wyoming"
endpoint = "tcp://127.0.0.1:10242"
capabilities = ["audio_out"]
memory_peak_mb = 1500
budget_ms = { p50 = 400, p90 = 850 }
probe = "default"
fallback = "qwen3-worker"

[openai_speech]
upstream_path = "/v1/tts/stream" # non-OpenAI streaming route
accepted_media_types = [
    "audio/x-raw",
    "audio/pcm",
]
"#;
    let hp = parse_hardpoint_toml(manifest).unwrap();
    let (upstream_path, accepted_media_types) = resolve_settings(Some(&hp), None, None).unwrap();
    assert_eq!(upstream_path, "/v1/tts/stream");
    assert_eq!(accepted_media_types, vec!["audio/x-raw", "audio/pcm"]);

    let (listener, port) = fixture_listener().await;
    let payload = pcm(FRAME_BYTES, 13);
    let sent = payload.clone();
    let server = tokio::spawn(async move {
        let (mut stream, asked) = accept(&listener).await;
        let head = b"HTTP/1.1 200 OK\r\nContent-Type: audio/x-raw; rate=24000\r\nTransfer-Encoding: chunked\r\n\r\n";
        stream.get_mut().write_all(head).await.unwrap();
        write_chunk(&mut stream, &sent).await;
        stream.get_mut().write_all(b"0\r\n\r\n").await.unwrap();
        asked
    });
    let config = ShimConfig {
        upstream: Upstream::parse(&format!("http://127.0.0.1:{port}")).unwrap(),
        upstream_path,
        accepted_media_types,
        rate: 24_000,
        voice: Some("vivian".to_string()),
        model: None,
        language: None,
        program: "qwen3-tts-stream".to_string(),
    };
    let shim = start_shim_with(config).await;
    let mut gateway = Gateway::synthesize(shim, json!({ "text": "Stream check." })).await;
    let events = gateway.until_end().await;

    assert_eq!(kinds(&events), ["audio-start", "audio-chunk", "audio-stop"]);
    assert_eq!(audio(&events), payload);

    let asked = finished(server).await;
    assert!(
        asked.head.starts_with("POST /v1/tts/stream HTTP/1.1\r\n"),
        "{}",
        asked.head
    );
    assert!(
        asked.head.contains("Accept: audio/x-raw, audio/pcm\r\n"),
        "{}",
        asked.head
    );
}

/// Custom accepted media types reject non-matching upstream responses, and defaults remain backward compatible.
#[tokio::test]
async fn speech_rejects_unaccepted_media_type_and_preserves_defaults() {
    let (listener, port) = fixture_listener().await;
    tokio::spawn(async move {
        let (mut stream, _) = accept(&listener).await;
        let answer = b"HTTP/1.1 200 OK\r\nContent-Type: audio/pcm\r\nContent-Length: 4\r\n\r\nABCD";
        stream.get_mut().write_all(answer).await.unwrap();
    });
    let config = ShimConfig {
        upstream: Upstream::parse(&format!("http://127.0.0.1:{port}")).unwrap(),
        upstream_path: "/v1/tts/stream".to_string(),
        accepted_media_types: vec!["audio/wav".to_string()],
        rate: 24_000,
        voice: None,
        model: None,
        language: None,
        program: "strict-media".to_string(),
    };
    let shim = start_shim_with(config).await;
    let mut gateway = Gateway::synthesize(shim, json!({ "text": "Wrong media." })).await;
    let events = gateway.until_end().await;
    assert_eq!(kinds(&events), ["error"]);
    let words = events[0].data["text"].as_str().unwrap();
    assert!(
        words.contains("audio/pcm") && words.contains("audio/wav"),
        "{words}"
    );

    let (default_path, default_media) = resolve_settings(None, None, None).unwrap();
    assert_eq!(default_path, DEFAULT_UPSTREAM_PATH);
    assert_eq!(
        default_media,
        vec!["audio/pcm", "audio/l16", "application/octet-stream"]
    );
}

#[test]
fn speech_path_media_validation_and_hardpoint_precedence() {
    for good in [
        "/",
        "/v1/audio/speech",
        "/v1/tts/stream",
        "/v1/text:synthesize",
    ] {
        assert_eq!(validate_upstream_path(good).unwrap(), good);
    }
    for bad in [
        "",
        "v1/tts/stream",
        "//evil.test/v1/tts",
        "/v1//tts",
        "http://127.0.0.1:8080/v1/tts",
        "/http://evil.test/v1/tts",
        "/v1/../admin",
        "/v1/./speech",
        "/v1/..",
        "/v1/%2e%2e/admin",
        "/v1/tts\r\nX-Injected: 1",
        "/v1/tts\nX-Injected: 1",
        "/v1/tts HTTP/1.1",
        "/v1/tts?format=wav",
        "/v1/tts#frag",
        "/v1\\..\\admin",
        "/v1/tts@evil",
        &format!("/{}", "a".repeat(300)),
    ] {
        assert!(validate_upstream_path(bad).is_err(), "must reject {bad:?}");
    }

    for (raw, want) in [
        ("audio/PCM", "audio/pcm"),
        ("audio/x-wav", "audio/x-wav"),
        ("application/octet-stream", "application/octet-stream"),
    ] {
        assert_eq!(validate_media_type(raw).unwrap(), want);
    }
    for bad in [
        "",
        "audio",
        "audio/",
        "/pcm",
        "audio/*",
        "audio/pcm; rate=24000",
        "audio/pcm\r\nX-Inject: 1",
        "audio/pcm, audio/wav",
        "audio/pcm/extra",
        " audio/pcm",
    ] {
        assert!(validate_media_type(bad).is_err(), "must reject {bad:?}");
    }
    assert!(validate_media_types(&[]).is_err());
    let too_many: Vec<String> = (0..17).map(|i| format!("audio/x-{i}")).collect();
    assert!(validate_media_types(&too_many).is_err());

    let hp = parse_hardpoint_toml(
        "[openai_speech]\nupstream_path = '/v1/tts/stream'\naccepted_media_types = ['audio/WAV', 'audio/pcm', 'audio/wav']\n",
    )
    .unwrap();
    assert_eq!(hp.upstream_path.as_deref(), Some("/v1/tts/stream"));
    assert_eq!(
        hp.accepted_media_types.as_deref(),
        Some(&["audio/wav".to_string(), "audio/pcm".to_string()][..])
    );
    let cli_media = vec!["audio/l16".to_string()];
    let (path, media) = resolve_settings(Some(&hp), Some("/v2/speak"), Some(&cli_media)).unwrap();
    assert_eq!(path, "/v2/speak");
    assert_eq!(media, vec!["audio/l16"]);
}
