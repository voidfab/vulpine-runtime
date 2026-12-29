//! Formal randomized adversarial invariants for `vulpine-mynah-stt-shim`.

use mynah_stt_shim::mapper::{Mapper, MapperConfig, Out};
use mynah_stt_shim::serve::ShimConfig;
use serde_json::{json, Value};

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
}

#[test]
fn formal_upstream_ssrf_smuggling_and_query_invariants() {
    let mut rng = SplitMix64::new(0xA111_B222_C333_D444);

    // Regression pins for URL authority / userinfo / fragment / CRLF / case-variant query bypasses
    let attacks = [
        ("ws://[::1]@evil.test:8090/v1/audio/stream", "en-US"),
        ("ws://127.0.0.1:@evil.test/v1/audio/stream", "en-US"),
        ("ws://localhost:@evil.test/v1/audio/stream", "en-US"),
        ("ws://[::1]evil.test/v1/audio/stream", "en-US"),
        ("ws://[::1]:0/v1/audio/stream", "en-US"),
        ("ws://127.0.0.1:0/v1/audio/stream", "en-US"),
        ("ws://127.0.0.1:notaport/v1/audio/stream", "en-US"),
        ("ws://127.0.0.1:8090/v1/audio/stream#frag", "en-US"),
        (
            "ws://127.0.0.1:8090/v1/audio/stream HTTP/1.1\r\nHost: evil",
            "en-US",
        ),
        ("ws://127.0.0.1:8090/v1/audio/stream\r\n", "en-US"),
        ("ws://127.0.0.1:8090/v1/audio/stream?FORMAT=s16le", "en-US"),
        ("ws://127.0.0.1:8090/v1/audio/stream?Rate=24000", "en-US"),
        ("wss://127.0.0.1:8090/v1/audio/stream", "en-US"),
        ("http://127.0.0.1:8090/v1/audio/stream", "en-US"),
        ("ws://192.0.2.5:8090/v1/audio/stream", "en-US"),
        ("ws://127.0.0.1:8090/v1/audio/stream", "en-US&format=s16le"),
        ("ws://127.0.0.1:8090/v1/audio/stream", "en\r\n"),
    ];
    for (url, lang) in attacks {
        assert!(
            ShimConfig::new(url, lang, MapperConfig::default()).is_err(),
            "must reject {url:?} lang={lang:?}"
        );
    }

    // 512 randomized SSRF & malformed URL trials
    let schemes = ["ws://", "wss://", "http://", "https://", "ftp://", ""];
    let bad_hosts = [
        "192.0.2.1",
        "203.0.113.5",
        "169.254.169.254",
        "example.com",
        "[fe80::1]",
        "[::1]@evil.test",
        "127.0.0.1:@evil.test",
        "localhost:@evil.test",
        "[::1]junk",
    ];
    for _ in 0..512 {
        let scheme = rng.pick(&schemes);
        let host = rng.pick(&bad_hosts);
        let port = 1 + rng.range(65534);
        let url = format!("{scheme}{host}:{port}/v1/audio/stream");
        assert!(
            ShimConfig::new(&url, "en-US", MapperConfig::default()).is_err(),
            "SSRF candidate accepted: {url:?}"
        );
    }

    // Valid loopback configs always include format=f32le and never contain # or whitespace
    let good_hosts = ["127.0.0.1", "127.0.0.99", "localhost", "[::1]"];
    for _ in 0..256 {
        let host = rng.pick(&good_hosts);
        let port = 1 + rng.range(65534);
        let url = format!("ws://{host}:{port}/v1/audio/stream");
        let cfg = ShimConfig::new(&url, "en-US", MapperConfig::default()).unwrap();
        assert!(cfg.upstream.contains("format=f32le"));
        assert!(!cfg.upstream.contains('#'));
        assert!(!cfg.upstream.bytes().any(|b| b <= 0x20 || b == 0x7f));
    }
}

#[test]
fn formal_audio_nan_inf_sanitization_and_alignment_invariants() {
    let mut rng = SplitMix64::new(0xB222_C333_D444_E555);
    let mut mapper = Mapper::default();

    // Non-multiple-of-4 frames always emit a worker error and zero upstream audio
    for _ in 0..256 {
        let rem = 1 + rng.range(3);
        let len = rng.range(128) * 4 + rem;
        let bytes = vec![0u8; len];
        let outs = mapper.on_worker_audio(&bytes);
        assert_eq!(outs.len(), 1);
        match &outs[0] {
            Out::Worker(text) => {
                let v: Value = serde_json::from_str(text).unwrap();
                assert_eq!(v["type"], "error");
            }
            other => panic!("expected error, got {other:?}"),
        }
    }

    // 512 trials injecting NaN, +/-Inf, subnormals, extreme values -> output ALWAYS finite & non-poisoned
    let specials = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MAX,
        f32::MIN,
        -0.0_f32,
        f32::MIN_POSITIVE,
        1e-40_f32,
        1.0_f32,
        -1.0_f32,
    ];
    for _ in 0..512 {
        let n = 1 + rng.range(96);
        let mut raw = Vec::with_capacity(n * 4);
        for _ in 0..n {
            let s = if rng.range(3) == 0 {
                *rng.pick(&specials)
            } else {
                let bits = (rng.next_u64() & 0xffff_ffff) as u32;
                f32::from_bits(bits)
            };
            raw.extend_from_slice(&s.to_le_bytes());
        }
        for out in mapper.on_worker_audio(&raw) {
            if let Out::UpstreamAudio(bytes) = out {
                assert_eq!(bytes.len() % 4, 0);
                for chunk in bytes.chunks_exact(4) {
                    let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    assert!(v.is_finite(), "non-finite sample leaked upstream: {v}");
                }
            }
        }
    }

    // Follow-up clean sine frame must produce purely finite, bounded output (resampler not poisoned)
    let clean: Vec<u8> = (0..480)
        .flat_map(|i| ((i as f32 * 0.1).sin() * 0.5).to_le_bytes())
        .collect();
    let outs = mapper.on_worker_audio(&clean);
    assert!(!outs.is_empty());
    for out in outs {
        if let Out::UpstreamAudio(bytes) = out {
            for chunk in bytes.chunks_exact(4) {
                let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                assert!(v.is_finite() && v.abs() <= 2.0, "poisoned output: {v}");
            }
        }
    }
}

#[test]
fn formal_mapper_state_machine_fuzz_invariants() {
    let mut rng = SplitMix64::new(0xC333_D444_E555_F666);

    for trial in 0..32 {
        let gap = if trial % 4 == 0 {
            0
        } else {
            10 + (rng.range(400) as u32)
        };
        let mut mapper = Mapper::new(MapperConfig {
            text_gap_ms: gap,
            max_utterance_ms: gap.saturating_mul(3),
        });
        for _ in 0..64 {
            let outs = match rng.range(10) {
                0 => {
                    let frames = rng.range(240);
                    let pcm = vec![0u8; frames * 4];
                    mapper.on_worker_audio(&pcm)
                }
                1 => mapper.on_worker_text(r#"{"type":"getstatus"}"#),
                2 => mapper.on_worker_text(r#"{"type":"stop"}"#),
                3 => mapper.on_worker_text(r#"{"type":"flush"}"#),
                4 => mapper.on_worker_text("{bad"),
                5 => {
                    let t0 = if rng.range(2) == 0 { 0.0 } else { 1.25 };
                    let text = if rng.range(4) == 0 {
                        "x".repeat(4096)
                    } else {
                        " hello".to_string()
                    };
                    mapper.on_upstream_text(
                        &json!({"type": "delta", "text": text, "t0": t0}).to_string(),
                    )
                }
                6 => mapper.on_upstream_text(r#"{"type":"eou"}"#),
                7 => mapper.on_upstream_text(r#"{"type":"done"}"#),
                8 => mapper.on_upstream_text(
                    &json!({"type": "error", "code": "bad\ncode", "message": "m\r\n".repeat(100)})
                        .to_string(),
                ),
                _ => mapper.on_upstream_text("{not-json"),
            };

            for out in outs {
                match out {
                    Out::Worker(text) => {
                        let v: Value = serde_json::from_str(&text).expect("valid worker JSON");
                        if let Some(id) = v.get("utteranceId") {
                            assert!(id.as_u64().unwrap_or(0) >= 1);
                        }
                        if v["type"] == "error" {
                            let msg = v["message"].as_str().unwrap();
                            assert!(!msg.contains(['\r', '\n']));
                            assert!(msg.chars().count() <= 240);
                        }
                        if let Some(t) = v.get("text").and_then(Value::as_str) {
                            assert!(t.len() <= 256 * 1024);
                        }
                    }
                    Out::UpstreamText(text) => {
                        let v: Value = serde_json::from_str(&text).expect("valid upstream JSON");
                        assert!(matches!(v["type"].as_str(), Some("finalize" | "reset")));
                    }
                    Out::UpstreamAudio(bytes) => {
                        assert_eq!(bytes.len() % 4, 0);
                    }
                }
            }
        }
    }
}
