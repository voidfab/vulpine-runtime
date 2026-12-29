//! Sentence splitting and 1-ahead pipelining against fake whole-buffer upstreams.

use std::{
    net::SocketAddr,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};

use openai_speech_shim::{
    config::default_accepted_media_types,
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
    sync::{mpsc, oneshot, Notify},
    time::timeout,
};

const EVENT_WAIT: Duration = Duration::from_secs(3);

async fn fixture_listener() -> (TcpListener, u16) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    (listener, port)
}

async fn read_request_body(stream: &mut BufReader<TcpStream>) -> Value {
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
        .expect("Content-Length");
    let mut body = vec![0; length];
    stream.read_exact(&mut body).await.unwrap();
    serde_json::from_slice(&body).unwrap()
}

fn pcm(len: usize, seed: u8) -> Vec<u8> {
    (0..len)
        .map(|i| u8::try_from(i % 251).unwrap().wrapping_add(seed))
        .collect()
}

fn wav_24k_mono(pcm_bytes: &[u8]) -> Vec<u8> {
    let riff_size = u32::try_from(36 + pcm_bytes.len()).unwrap();
    let data_size = u32::try_from(pcm_bytes.len()).unwrap();
    let mut out = Vec::with_capacity(44 + pcm_bytes.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16_u32.to_le_bytes());
    out.extend_from_slice(&1_u16.to_le_bytes());
    out.extend_from_slice(&1_u16.to_le_bytes());
    out.extend_from_slice(&24_000_u32.to_le_bytes());
    out.extend_from_slice(&48_000_u32.to_le_bytes());
    out.extend_from_slice(&2_u16.to_le_bytes());
    out.extend_from_slice(&16_u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_size.to_le_bytes());
    out.extend_from_slice(pcm_bytes);
    out
}

async fn start_shim(port: u16, accepted_media_types: Vec<String>) -> SocketAddr {
    let config = ShimConfig {
        upstream: Upstream::parse(&format!("http://127.0.0.1:{port}")).unwrap(),
        upstream_path: SPEECH_PATH.to_string(),
        accepted_media_types,
        rate: 24_000,
        voice: Some("alloy".to_string()),
        model: None,
        language: None,
        program: "pipeline-fixture".to_string(),
    };
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(serve(listener, Arc::new(config)));
    addr
}

struct Gateway {
    reader: BufReader<OwnedReadHalf>,
    _writer: OwnedWriteHalf,
}

impl Gateway {
    async fn synthesize(shim: SocketAddr, text: &str) -> Self {
        let (read_half, mut writer) = TcpStream::connect(shim).await.unwrap().into_split();
        writer
            .write_all(&Event::new("synthesize", Some(json!({ "text": text }))).encode())
            .await
            .unwrap();
        Self {
            reader: BufReader::new(read_half),
            _writer: writer,
        }
    }

    async fn next(&mut self) -> Event {
        timeout(EVENT_WAIT, read_event(&mut self.reader))
            .await
            .expect("shim timed out")
            .unwrap()
            .expect("shim closed")
    }

    async fn until_end(&mut self) -> Vec<Event> {
        let mut events = Vec::new();
        loop {
            let ev = self.next().await;
            let done = matches!(ev.kind.as_str(), "audio-stop" | "error");
            events.push(ev);
            if done {
                return events;
            }
        }
    }
}

/// First audio arrives immediately after sentence 1 returns while sentence 2 is still blocked,
/// sentence `i+1` starts rendering ahead while sentence `i` is emitting, and concurrency stays
/// bounded to at most 1 ahead (sentence 3 never arrives while sentence 2 is blocked).
#[tokio::test]
async fn pipeline_first_audio_after_sentence_one_and_bounded_one_ahead() {
    let (listener, port) = fixture_listener().await;
    let p1 = pcm(2048, 11);
    let p2 = pcm(2048, 22);
    let p3 = pcm(2048, 33);
    let p4 = pcm(2048, 44);
    let payloads = Arc::new([p1.clone(), p2.clone(), p3.clone(), p4.clone()]);

    let (seen_tx, mut seen_rx) = mpsc::unbounded_channel::<String>();
    let (s1_tail_tx, s1_tail_rx) = oneshot::channel::<()>();
    let (s2_go_tx, s2_go_rx) = oneshot::channel::<()>();
    let (s3_go_tx, s3_go_rx) = oneshot::channel::<()>();
    let (s4_go_tx, s4_go_rx) = oneshot::channel::<()>();

    let req_count = Arc::new(AtomicUsize::new(0));
    let req_count_srv = Arc::clone(&req_count);
    let payloads_srv = Arc::clone(&payloads);
    tokio::spawn(async move {
        let mut s1_tail_rx = Some(s1_tail_rx);
        let mut gates = [Some(s2_go_rx), Some(s3_go_rx), Some(s4_go_rx)];
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            let idx = req_count_srv.fetch_add(1, Ordering::SeqCst);
            let seen_tx = seen_tx.clone();
            let data = payloads_srv[idx].clone();
            let tail_gate = if idx == 0 { s1_tail_rx.take() } else { None };
            let head_gate = if (1..=3).contains(&idx) {
                gates[idx - 1].take()
            } else {
                None
            };
            tokio::spawn(async move {
                let mut reader = BufReader::new(stream);
                let body = read_request_body(&mut reader).await;
                let input = body["input"].as_str().unwrap().to_string();
                drop(seen_tx.send(input));
                if let Some(gate) = head_gate {
                    drop(gate.await);
                }
                let head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: audio/pcm\r\nContent-Length: {}\r\n\r\n",
                    data.len()
                );
                let half = data.len() / 2;
                reader.get_mut().write_all(head.as_bytes()).await.unwrap();
                reader.get_mut().write_all(&data[..half]).await.unwrap();
                reader.get_mut().flush().await.unwrap();
                if let Some(gate) = tail_gate {
                    drop(gate.await);
                }
                reader.get_mut().write_all(&data[half..]).await.unwrap();
                reader.get_mut().flush().await.unwrap();
            });
        }
    });

    let shim = start_shim(port, default_accepted_media_types()).await;
    let mut gw = Gateway::synthesize(
        shim,
        "First sentence. Second sentence. Third sentence. Fourth sentence.",
    )
    .await;

    // Sentence 1 arrives first, and while sentence 1 is still mid-body, sentence 2 arrives ahead.
    assert_eq!(
        timeout(EVENT_WAIT, seen_rx.recv()).await.unwrap().unwrap(),
        "First sentence."
    );
    assert_eq!(
        timeout(EVENT_WAIT, seen_rx.recv()).await.unwrap().unwrap(),
        "Second sentence."
    );
    // Unblock sentence 1's second half while sentence 2 remains blocked.
    s1_tail_tx.send(()).unwrap();

    // Gateway receives audio-start and all of sentence 1's PCM while sentence 2 is still blocked.
    assert_eq!(gw.next().await.kind, "audio-start");
    let mut got_p1 = Vec::new();
    while got_p1.len() < p1.len() {
        let ev = gw.next().await;
        assert_eq!(ev.kind, "audio-chunk");
        got_p1.extend_from_slice(&ev.payload);
    }
    assert_eq!(got_p1, p1);

    // Bounded concurrency: sentence 3 MUST NOT have started while sentence 2 is still blocked.
    tokio::time::sleep(Duration::from_millis(80)).await;
    assert_eq!(req_count.load(Ordering::SeqCst), 2);
    assert!(seen_rx.try_recv().is_err());

    // Release sentence 2 -> sentence 3 starts rendering ahead, sentence 4 still waits.
    s2_go_tx.send(()).unwrap();
    assert_eq!(
        timeout(EVENT_WAIT, seen_rx.recv()).await.unwrap().unwrap(),
        "Third sentence."
    );
    let mut got_p2 = Vec::new();
    while got_p2.len() < p2.len() {
        let ev = gw.next().await;
        assert_eq!(ev.kind, "audio-chunk");
        got_p2.extend_from_slice(&ev.payload);
    }
    assert_eq!(got_p2, p2);
    tokio::time::sleep(Duration::from_millis(80)).await;
    assert_eq!(req_count.load(Ordering::SeqCst), 3);

    // Release sentence 3 -> sentence 4 starts rendering ahead.
    s3_go_tx.send(()).unwrap();
    assert_eq!(
        timeout(EVENT_WAIT, seen_rx.recv()).await.unwrap().unwrap(),
        "Fourth sentence."
    );
    s4_go_tx.send(()).unwrap();

    let tail = gw.until_end().await;
    assert_eq!(tail.last().unwrap().kind, "audio-stop");
    let rest_audio: Vec<u8> = tail
        .iter()
        .filter(|ev| ev.kind == "audio-chunk")
        .flat_map(|ev| ev.payload.iter().copied())
        .collect();
    let mut want_rest = p3;
    want_rest.extend_from_slice(&p4);
    assert_eq!(rest_audio, want_rest);
    assert_eq!(req_count.load(Ordering::SeqCst), 4);
}

/// Single-sentence synthesize (including abbreviations/decimals) sends exactly one upstream POST.
#[tokio::test]
async fn pipeline_single_sentence_sends_exactly_one_request() {
    let (listener, port) = fixture_listener().await;
    let payload = pcm(1024, 5);
    let sent = payload.clone();
    let count = Arc::new(AtomicUsize::new(0));
    let count_srv = Arc::clone(&count);
    let (asked_tx, asked_rx) = oneshot::channel::<String>();
    tokio::spawn(async move {
        let mut asked_tx = Some(asked_tx);
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            count_srv.fetch_add(1, Ordering::SeqCst);
            let mut reader = BufReader::new(stream);
            let body = read_request_body(&mut reader).await;
            if let Some(tx) = asked_tx.take() {
                drop(tx.send(body["input"].as_str().unwrap().to_string()));
            }
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: audio/pcm\r\nContent-Length: {}\r\n\r\n",
                sent.len()
            );
            reader.get_mut().write_all(head.as_bytes()).await.unwrap();
            reader.get_mut().write_all(&sent).await.unwrap();
        }
    });

    let shim = start_shim(port, default_accepted_media_types()).await;
    let text = "Dr. Smith paid $3.14 on Jan. 5 at example.com.";
    let mut gw = Gateway::synthesize(shim, text).await;
    let events = gw.until_end().await;
    assert_eq!(events.first().unwrap().kind, "audio-start");
    assert_eq!(events.last().unwrap().kind, "audio-stop");
    assert_eq!(asked_rx.await.unwrap(), text);
    assert_eq!(count.load(Ordering::SeqCst), 1);
}

/// Multi-sentence WAV responses strip each RIFF/WAVE header, validate format, and emit seamless PCM.
#[tokio::test]
async fn pipeline_concatenates_multi_sentence_wav_cleanly() {
    let (listener, port) = fixture_listener().await;
    let p1 = pcm(1024, 1);
    let p2 = pcm(1024, 2);
    let w1 = wav_24k_mono(&p1);
    let w2 = wav_24k_mono(&p2);
    let wavs = Arc::new([w1, w2]);
    let idx_ctr = Arc::new(AtomicUsize::new(0));
    let wavs_srv = Arc::clone(&wavs);
    tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            let idx = idx_ctr.fetch_add(1, Ordering::SeqCst);
            let data = wavs_srv[idx].clone();
            tokio::spawn(async move {
                let mut reader = BufReader::new(stream);
                drop(read_request_body(&mut reader).await);
                let head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: audio/wav\r\nContent-Length: {}\r\n\r\n",
                    data.len()
                );
                reader.get_mut().write_all(head.as_bytes()).await.unwrap();
                reader.get_mut().write_all(&data).await.unwrap();
            });
        }
    });

    let shim = start_shim(port, vec!["audio/wav".to_string()]).await;
    let mut gw = Gateway::synthesize(shim, "Hello there. General Kenobi.").await;
    let events = gw.until_end().await;
    assert_eq!(events.iter().filter(|e| e.kind == "audio-start").count(), 1);
    assert_eq!(events.last().unwrap().kind, "audio-stop");
    let got: Vec<u8> = events
        .iter()
        .filter(|e| e.kind == "audio-chunk")
        .flat_map(|e| e.payload.iter().copied())
        .collect();
    let mut want = p1;
    want.extend_from_slice(&p2);
    assert_eq!(got, want);
}

/// An upstream error on sentence 2 propagates as Wyoming `error` and never starts sentence 3.
#[tokio::test]
async fn pipeline_error_on_second_sentence_aborts_cleanly_without_third() {
    let (listener, port) = fixture_listener().await;
    let p1 = pcm(1024, 7);
    let count = Arc::new(AtomicUsize::new(0));
    let count_srv = Arc::clone(&count);
    tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            let idx = count_srv.fetch_add(1, Ordering::SeqCst);
            let p1 = p1.clone();
            tokio::spawn(async move {
                let mut reader = BufReader::new(stream);
                drop(read_request_body(&mut reader).await);
                if idx == 0 {
                    let head = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: audio/pcm\r\nContent-Length: {}\r\n\r\n",
                        p1.len()
                    );
                    reader.get_mut().write_all(head.as_bytes()).await.unwrap();
                    reader.get_mut().write_all(&p1).await.unwrap();
                } else {
                    let body = r#"{"error":{"message":"engine overloaded"}}"#;
                    let resp = format!(
                        "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                        body.len()
                    );
                    reader.get_mut().write_all(resp.as_bytes()).await.unwrap();
                }
            });
        }
    });

    let shim = start_shim(port, default_accepted_media_types()).await;
    let mut gw = Gateway::synthesize(shim, "Sentence one. Sentence two. Sentence three.").await;
    let events = gw.until_end().await;
    assert_eq!(events.first().unwrap().kind, "audio-start");
    let last = events.last().unwrap();
    assert_eq!(last.kind, "error");
    assert!(last.data["text"]
        .as_str()
        .unwrap()
        .contains("engine overloaded"));
    tokio::time::sleep(Duration::from_millis(60)).await;
    assert_eq!(count.load(Ordering::SeqCst), 2);
}

/// Client disconnect mid-pipeline aborts the prefetched next-sentence HTTP connection immediately.
#[tokio::test]
async fn pipeline_client_disconnect_cancels_prefetched_sentence() {
    let (listener, port) = fixture_listener().await;
    let p1 = pcm(1024, 9);
    let s2_seen = Arc::new(Notify::new());
    let s2_seen_srv = Arc::clone(&s2_seen);
    let (s2_closed_tx, s2_closed_rx) = oneshot::channel::<usize>();
    let idx_ctr = Arc::new(AtomicUsize::new(0));

    tokio::spawn(async move {
        let mut s2_closed_tx = Some(s2_closed_tx);
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            let idx = idx_ctr.fetch_add(1, Ordering::SeqCst);
            let p1 = p1.clone();
            let s2_seen_srv = Arc::clone(&s2_seen_srv);
            let closed_tx = if idx == 1 { s2_closed_tx.take() } else { None };
            tokio::spawn(async move {
                let mut reader = BufReader::new(stream);
                drop(read_request_body(&mut reader).await);
                if idx == 0 {
                    let head = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: audio/pcm\r\nContent-Length: {}\r\n\r\n",
                        p1.len()
                    );
                    reader.get_mut().write_all(head.as_bytes()).await.unwrap();
                    reader.get_mut().write_all(&p1).await.unwrap();
                } else if let Some(tx) = closed_tx {
                    s2_seen_srv.notify_one();
                    let mut buf = [0_u8; 32];
                    let n = reader.read(&mut buf).await.unwrap_or(0);
                    #[expect(clippy::let_underscore_must_use, reason = "the receiver may be gone")]
                    let _ = tx.send(n);
                }
            });
        }
    });

    let shim = start_shim(port, default_accepted_media_types()).await;
    let mut gw = Gateway::synthesize(shim, "Sentence one. Sentence two. Sentence three.").await;
    assert_eq!(gw.next().await.kind, "audio-start");
    assert_eq!(gw.next().await.kind, "audio-chunk");
    timeout(EVENT_WAIT, s2_seen.notified()).await.unwrap();

    // Disconnect client while sentence 2 is in-flight -> sentence 2's socket must close promptly.
    drop(gw);
    let read_res = timeout(EVENT_WAIT, s2_closed_rx).await.unwrap().unwrap();
    assert_eq!(read_res, 0, "prefetched sentence 2 HTTP stream must close");
}
