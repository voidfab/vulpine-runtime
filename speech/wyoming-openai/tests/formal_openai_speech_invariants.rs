//! Formal randomized adversarial invariants for `vulpine-openai-speech-shim`.

use openai_speech_shim::config::{
    default_accepted_media_types, validate_media_type, validate_upstream_path,
    DEFAULT_UPSTREAM_PATH,
};
use openai_speech_shim::http::{Response, Upstream};
use openai_speech_shim::pcm::EvenBytes;
use openai_speech_shim::serve::ShimConfig;
use openai_speech_shim::wyoming::{read_event, Event, BLOCK_MAX_BYTES, HEADER_MAX_BYTES};
use serde_json::{json, Value};
use tokio::io::BufReader;
use vulpine_helper_manifest::best_effort;

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn range(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }

    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.range(items.len())]
    }

    fn bytes(&mut self, max_len: usize) -> Vec<u8> {
        let len = self.range(max_len + 1);
        (0..len).map(|_| (self.next_u64() & 0xff) as u8).collect()
    }
}

#[test]
fn formal_upstream_parse_ssrf_and_crlf_invariants() {
    let mut rng = SplitMix64::new(0xD111_E222_F333_0444);

    // Regression pins: IPv6 trailing junk, userinfo, fragments, CRLF request smuggling
    let attacks = [
        "http://[::1]@evil.test:8080/v1",
        "http://[::1]garbage/v1",
        "http://[::1]:0/v1",
        "http://127.0.0.1:@evil.test/v1",
        "http://user@127.0.0.1:8080/v1",
        "http://127.0.0.1:8080/api HTTP/1.1\r\nHost: evil\r\n\r\nGET /",
        "http://127.0.0.1:8080/api\r\nX-Injected: 1",
        "http://127.0.0.1:8080/api\nX-Injected: 1",
        "http://127.0.0.1:8080/api\0",
        "http://127.0.0.1:8080/api#frag",
        "https://127.0.0.1:8080",
        "http://169.254.169.254/latest",
        "http://192.0.2.5:8080",
        "http://[::ffff:127.0.0.1]:8080",
    ];
    for url in attacks {
        assert!(Upstream::parse(url).is_err(), "must reject {url:?}");
    }

    let schemes = ["http://", "https://", "ws://", "file://", ""];
    let bad_hosts = [
        "192.0.2.2",
        "198.51.100.1",
        "169.254.169.254",
        "example.org",
        "[fe80::1]",
        "[::1]@evil.test",
        "[::1]tail",
        "user@localhost",
    ];
    for _ in 0..512 {
        let url = format!(
            "{}{}:{}/base",
            rng.pick(&schemes),
            rng.pick(&bad_hosts),
            1 + rng.range(65534)
        );
        assert!(Upstream::parse(&url).is_err(), "accepted {url:?}");
    }

    // Valid loopback URLs always round-trip cleanly with no whitespace/control chars
    let good_hosts = ["127.0.0.1", "127.0.0.42", "localhost", "[::1]"];
    for _ in 0..256 {
        let host = rng.pick(&good_hosts);
        let port = 1 + rng.range(65534);
        let url = format!("http://{host}:{port}/api/");
        let parsed = Upstream::parse(&url).unwrap();
        let shown = parsed.display();
        assert_eq!(shown, format!("http://{host}:{port}/api"));
        assert!(!shown.bytes().any(|b| b <= 0x20 || b == 0x7f || b == b'#'));
    }
}

#[tokio::test]
async fn formal_wyoming_framing_roundtrip_and_dos_invariants() {
    let mut rng = SplitMix64::new(0xE222_F333_0444_1555);

    // 512 randomized Event encode -> read_event round-trips
    for _ in 0..512 {
        let kind = format!("ev\n_{}", rng.range(100));
        let data = if rng.range(2) == 0 {
            Some(json!({ "text": format!("hello_{}", rng.next_u64()), "n": rng.range(500) }))
        } else {
            None
        };
        let payload = rng.bytes(256);
        let event = Event::new(&kind, data).with_payload(payload);
        let bytes = event.encode();
        let nl = bytes.iter().position(|&b| b == b'\n').unwrap();
        assert!(nl < HEADER_MAX_BYTES as usize);
        let mut reader = BufReader::new(bytes.as_slice());
        let decoded = read_event(&mut reader).await.unwrap().unwrap();
        assert_eq!(decoded, event);
        assert_eq!(read_event(&mut reader).await.unwrap(), None);
    }

    // Oversized headers, oversized blocks, negative/malformed lengths, truncated streams -> Err
    let oversized_header = format!(
        "{{\"type\":\"{}\"}}\n",
        "a".repeat(HEADER_MAX_BYTES as usize + 32)
    );
    let mut r = BufReader::new(oversized_header.as_bytes());
    assert!(read_event(&mut r).await.is_err());

    let bad_frames = [
        format!(
            "{{\"type\":\"x\",\"data_length\":{}}}\n",
            BLOCK_MAX_BYTES + 1
        ),
        format!(
            "{{\"type\":\"x\",\"payload_length\":{}}}\n",
            BLOCK_MAX_BYTES + 1
        ),
        "{\"type\":\"x\",\"data_length\":-1}\n".to_string(),
        "{\"type\":\"x\",\"payload_length\":\"10\"}\n".to_string(),
        "{\"type\":\"x\",\"payload_length\":16}\nabc".to_string(),
        "{\"type\":\"x\",\"data_length\":16}\nabc".to_string(),
        "{\"no_type\":true}\n".to_string(),
        "[]\n".to_string(),
        "{bad".to_string(),
    ];
    for raw in bad_frames {
        let mut reader = BufReader::new(raw.as_bytes());
        assert!(read_event(&mut reader).await.is_err(), "must fail {raw:?}");
    }

    // 512 random adversarial byte inputs never panic
    for _ in 0..512 {
        let raw = rng.bytes(384);
        let mut reader = BufReader::new(raw.as_slice());
        if let Ok(Some(ev)) = read_event(&mut reader).await {
            assert!(ev.payload.len() <= BLOCK_MAX_BYTES);
        }
    }
}

#[test]
fn formal_even_bytes_conservation_and_alignment_invariants() {
    let mut rng = SplitMix64::new(0xF333_0444_1555_2666);

    for _ in 0..512 {
        let input = rng.bytes(1024);
        let mut splitter = EvenBytes::new();
        let mut reassembled = Vec::with_capacity(input.len());
        let mut pos = 0;
        while pos < input.len() {
            let step = rng.range(33);
            let end = (pos + step).min(input.len());
            let chunk = splitter.push(&input[pos..end]);
            assert_eq!(chunk.len() % 2, 0);
            reassembled.extend_from_slice(&chunk);
            pos = end;
        }
        if let Some(last) = splitter.finish() {
            assert_eq!(input.len() % 2, 1);
            reassembled.push(last);
        } else {
            assert_eq!(input.len() % 2, 0);
        }
        assert_eq!(reassembled, input);
    }
}

#[tokio::test]
async fn formal_http_response_framing_and_trailer_dos_invariants() {
    let mut rng = SplitMix64::new(0x0444_1555_2666_3777);

    // Malformed status lines & conflicting Content-Length must fail
    let bad_heads = [
        "NOTHTTP 200 OK\r\n\r\n".to_string(),
        "HTTP/1.1 abc OK\r\n\r\n".to_string(),
        "HTTP/1.1 200 OK\r\nContent-Length: 4\r\nContent-Length: 8\r\n\r\n".to_string(),
        "HTTP/1.1 200 OK\r\nContent-Length: -1\r\n\r\n".to_string(),
        format!("HTTP/1.1 200 OK\r\nX-Big: {}\r\n\r\n", "A".repeat(70_000)),
    ];
    for raw in bad_heads {
        let res = Response::read_head(BufReader::new(raw.as_bytes())).await;
        assert!(res.is_err(), "bad head accepted: {raw:?}");
    }

    // Regression pin: unbounded chunked trailers must fail once > HEAD_MAX_BYTES
    let mut huge_trailers = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n".to_vec();
    for _ in 0..1024 {
        huge_trailers.extend_from_slice(
            b"X-Trailer: 0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\r\n",
        );
    }
    huge_trailers.extend_from_slice(b"\r\n");
    let mut resp = Response::read_head(BufReader::new(huge_trailers.as_slice()))
        .await
        .unwrap();
    assert!(
        resp.next_piece().await.is_err(),
        "oversized trailers must fail"
    );

    // 256 randomized chunked responses preserve exact bytes
    for _ in 0..256 {
        let mut wire =
            b"HTTP/1.1 200 OK\r\nContent-Type: audio/pcm\r\nTransfer-Encoding: chunked\r\n\r\n"
                .to_vec();
        let mut want = Vec::new();
        let chunks = 1 + rng.range(8);
        for _ in 0..chunks {
            let piece = rng.bytes(128);
            if piece.is_empty() {
                continue;
            }
            wire.extend_from_slice(format!("{:x}\r\n", piece.len()).as_bytes());
            wire.extend_from_slice(&piece);
            wire.extend_from_slice(b"\r\n");
            want.extend_from_slice(&piece);
        }
        wire.extend_from_slice(b"0\r\n\r\n");
        let mut resp = Response::read_head(BufReader::new(wire.as_slice()))
            .await
            .unwrap();
        let mut got = Vec::new();
        while let Some(p) = resp.next_piece().await.unwrap() {
            got.extend_from_slice(&p);
        }
        assert_eq!(got, want);
    }

    // Request body JSON validity & voice override
    let cfg = ShimConfig {
        upstream: Upstream::parse("http://127.0.0.1:8080").unwrap(),
        upstream_path: DEFAULT_UPSTREAM_PATH.into(),
        accepted_media_types: default_accepted_media_types(),
        rate: 24_000,
        voice: Some("alloy".into()),
        model: Some("m".into()),
        language: Some("en".into()),
        program: "p".into(),
    };
    for _ in 0..256 {
        let text = format!("line\n\"{}\"", rng.next_u64());
        let body = cfg.request_body(&text, Some("override"));
        let parsed: Value = serde_json::from_str(&body.to_string()).unwrap();
        assert_eq!(parsed["input"], text);
        assert_eq!(parsed["voice"], "override");
        assert_eq!(parsed["response_format"], "pcm");
    }

    // Randomized upstream path & media type injection invariants
    for bad in [
        "v1/tts/stream",
        "//127.0.0.1/v1",
        "/v1/../secret",
        "/v1/tts\r\nHost: evil",
        "/http://evil.test/x",
    ] {
        assert!(validate_upstream_path(bad).is_err(), "must reject {bad:?}");
    }
    for bad in ["audio/pcm\r\nX: 1", "audio/*", "audio/pcm;q=1", ""] {
        assert!(validate_media_type(bad).is_err(), "must reject {bad:?}");
    }
}

#[tokio::test]
async fn formal_hardpoint_nofollow_fifo_and_strict_http_head_invariants() {
    #[cfg(unix)]
    {
        let dir = std::env::temp_dir().join(format!("wyoming-openai-files-{}", std::process::id()));
        best_effort::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let real = dir.join("real.toml");
        std::fs::write(&real, "[openai_speech]\nupstream_path = \"/v1/tts\"\n").unwrap();
        let link = dir.join("link.toml");
        std::os::unix::fs::symlink(&real, &link).unwrap();
        assert!(
            openai_speech_shim::config::load_hardpoint_file(&link).is_err(),
            "hardpoint symlink must be refused"
        );
        let fifo = dir.join("fifo.toml");
        assert!(std::process::Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .unwrap()
            .success());
        assert!(
            openai_speech_shim::config::load_hardpoint_file(&fifo).is_err(),
            "hardpoint FIFO must fail closed without blocking"
        );
        best_effort::remove_dir_all(&dir);
    }

    let mut too_many_headers = String::from("HTTP/1.1 200 OK\r\n");
    for i in 0..130 {
        too_many_headers.push_str(&format!("X-H{i}: v\r\n"));
    }
    too_many_headers.push_str("\r\n");

    for bad in [
        "HTTP/1.9 200 OK\r\n\r\n",
        "HTTP/1.1 99 OK\r\n\r\n",
        "HTTP/1.1 999 OK\r\n\r\n",
        "HTTP/1.1 200 OK\r\nContent-Length: +4\r\n\r\n",
        "HTTP/1.1 200 OK\r\nBareLine\r\n\r\n",
        "HTTP/1.1 200 OK\r\nBad Name: v\r\n\r\n",
        "HTTP/1.1 200 OK\r\nX-Ctl: a\x00b\r\n\r\n",
        too_many_headers.as_str(),
    ] {
        assert!(
            Response::read_head(BufReader::new(bad.as_bytes()))
                .await
                .is_err(),
            "strict head parser must reject {bad:?}"
        );
    }

    let signed_chunk =
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n+4\r\nABCD\r\n0\r\n\r\n";
    let mut resp = Response::read_head(BufReader::new(signed_chunk.as_slice()))
        .await
        .unwrap();
    assert!(
        resp.next_piece().await.is_err(),
        "signed chunk size must fail"
    );

    let bad_trailer =
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n0\r\nNotAHeader\r\n\r\n";
    let mut resp = Response::read_head(BufReader::new(bad_trailer.as_slice()))
        .await
        .unwrap();
    assert!(
        resp.next_piece().await.is_err(),
        "malformed trailer must fail"
    );

    let bounded = b"HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\n0123456789";
    let mut resp = Response::read_head(BufReader::new(bounded.as_slice()))
        .await
        .unwrap();
    assert_eq!(resp.read_bounded(4).await.unwrap(), b"0123");
}
