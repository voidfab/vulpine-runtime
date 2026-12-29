//! Formal randomized adversarial invariants for `vulpine-realtime-stt-shim`.

use realtime_stt_shim::mapper::{f32le_to_s16le, Mapper, Out, SessionConfig};
use realtime_stt_shim::serve::ShimConfig;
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
fn formal_upstream_ssrf_and_authority_smuggling_invariants() {
    let mut rng = SplitMix64::new(0x1555_2666_3777_4888);

    // Regression pins for URL authority / userinfo / fragment / CRLF bypasses
    let attacks = [
        "ws://[::1]@evil.test:8080/v1/realtime",
        "ws://127.0.0.1:@evil.test/v1/realtime",
        "ws://localhost:@evil.test/v1/realtime",
        "ws://[::1]evil.test/v1/realtime",
        "ws://[::1]:0/v1/realtime",
        "ws://127.0.0.1:0/v1/realtime",
        "ws://127.0.0.1:70000/v1/realtime",
        "ws://127.0.0.1:abc/v1/realtime",
        "ws://127.0.0.1:8080/v1/realtime#frag",
        "ws://127.0.0.1:8080/v1/realtime HTTP/1.1\r\nHost: evil",
        "ws://127.0.0.1:8080/v1/realtime\r\n",
        "ws://127.0.0.1:8080/v1/realtime\0",
        "wss://127.0.0.1:8080/v1/realtime",
        "http://127.0.0.1:8080/v1/realtime",
        "ws://169.254.169.254/v1/realtime",
        "ws://192.0.2.5:8080/v1/realtime",
    ];
    for url in attacks {
        assert!(
            ShimConfig::new(url, SessionConfig::default()).is_err(),
            "must reject {url:?}"
        );
    }

    let schemes = ["ws://", "wss://", "http://", "https://", ""];
    let bad_hosts = [
        "192.0.2.1",
        "203.0.113.9",
        "169.254.169.254",
        "example.com",
        "[fe80::1]",
        "[::1]@evil.test",
        "127.0.0.1:@evil.test",
        "localhost:@evil.test",
        "[::1]tail",
    ];
    for _ in 0..512 {
        let url = format!(
            "{}{}:{}/v1/realtime",
            rng.pick(&schemes),
            rng.pick(&bad_hosts),
            1 + rng.range(65534)
        );
        assert!(
            ShimConfig::new(&url, SessionConfig::default()).is_err(),
            "accepted {url:?}"
        );
    }

    let good_hosts = ["127.0.0.1", "127.0.0.7", "localhost", "[::1]"];
    for _ in 0..256 {
        let host = rng.pick(&good_hosts);
        let port = 1 + rng.range(65534);
        let url = format!("ws://{host}:{port}/v1/realtime?intent=transcription");
        let cfg = ShimConfig::new(&url, SessionConfig::default()).unwrap();
        assert_eq!(cfg.upstream, url);
    }
}

#[test]
fn formal_f32le_to_s16le_nan_inf_clamping_and_roundtrip_invariants() {
    let mut rng = SplitMix64::new(0x2666_3777_4888_5999);

    // Exact round-trip for 512 random batches of i16 samples
    for _ in 0..512 {
        let n = 1 + rng.range(128);
        let samples: Vec<i16> = (0..n).map(|_| (rng.next_u64() & 0xffff) as i16).collect();
        let f32le: Vec<u8> = samples
            .iter()
            .flat_map(|s| (f32::from(*s) / 32_768.0).to_le_bytes())
            .collect();
        let want: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        assert_eq!(f32le_to_s16le(&f32le), want);
    }

    // Special IEEE-754 bit patterns: NaN -> 0, +Inf -> i16::MAX, -Inf -> i16::MIN, random bits never panic
    let specials = [
        (f32::NAN, 0i16),
        (f32::from_bits(0x7fc0_0001), 0i16),
        (f32::INFINITY, i16::MAX),
        (f32::NEG_INFINITY, i16::MIN),
        (f32::MAX, i16::MAX),
        (f32::MIN, i16::MIN),
        (1.0, i16::MAX),
        (-1.0, i16::MIN),
        (0.0, 0i16),
        (-0.0, 0i16),
    ];
    for (val, expected) in specials {
        let got = f32le_to_s16le(&val.to_le_bytes());
        assert_eq!(got, expected.to_le_bytes(), "val={val:?}");
    }

    for _ in 0..512 {
        let n = rng.range(64);
        let bytes: Vec<u8> = (0..n * 4).map(|_| (rng.next_u64() & 0xff) as u8).collect();
        let s16 = f32le_to_s16le(&bytes);
        assert_eq!(s16.len(), n * 2);
    }
}

#[test]
fn formal_mapper_state_machine_and_memory_bound_invariants() {
    let mut rng = SplitMix64::new(0x3777_4888_5999_6AAA);

    // Non-multiple-of-4 audio always emits worker error
    let mut err_mapper = Mapper::default();
    for _ in 0..256 {
        let len = rng.range(64) * 4 + 1 + rng.range(3);
        let outs = err_mapper.on_worker_audio(&vec![0u8; len]);
        assert_eq!(outs.len(), 1);
        match &outs[0] {
            Out::Worker(text) => {
                let v: Value = serde_json::from_str(text).unwrap();
                assert_eq!(v["type"], "error");
            }
            other => panic!("expected worker error, got {other:?}"),
        }
    }

    // 32 randomized sessions x 64 adversarial events each
    let items = ["", "item_a", "item_b", "item_c", "item_d", "item_e"];
    for _ in 0..32 {
        let mut mapper = Mapper::new(SessionConfig {
            language: Some("en".into()),
            model: Some("test-model".into()),
        });
        let init: Value = serde_json::from_str(&mapper.session_update()).unwrap();
        assert_eq!(init["type"], "session.update");

        for _ in 0..64 {
            let item = *rng.pick(&items);
            let outs = match rng.range(14) {
                0 => {
                    let n = rng.range(64);
                    let pcm: Vec<u8> = (0..n * 4).map(|_| (rng.next_u64() & 0xff) as u8).collect();
                    mapper.on_worker_audio(&pcm)
                }
                1 => mapper.on_worker_text(r#"{"type":"getstatus"}"#),
                2 => mapper.on_worker_text(r#"{"type":"stop"}"#),
                3 => mapper.on_worker_text(r#"{"type":"flush"}"#),
                4 => {
                    let lang = *rng.pick(&["en", "de", "fr", " ", ""]);
                    mapper.on_worker_text(&json!({"type": "setlanguage", "lang": lang}).to_string())
                }
                5 => mapper.on_worker_text("{bad json"),
                6 => mapper.on_upstream_text(
                    &json!({"type": "input_audio_buffer.speech_started", "item_id": item})
                        .to_string(),
                ),
                7 => mapper.on_upstream_text(
                    &json!({"type": "input_audio_buffer.speech_stopped", "item_id": item})
                        .to_string(),
                ),
                8 => mapper.on_upstream_text(
                    &json!({"type": "input_audio_buffer.committed", "item_id": item}).to_string(),
                ),
                9 => {
                    let delta = if rng.range(4) == 0 {
                        "w".repeat(8192)
                    } else {
                        " word".to_string()
                    };
                    mapper.on_upstream_text(
                        &json!({
                            "type": "conversation.item.input_audio_transcription.delta",
                            "item_id": item,
                            "delta": delta
                        })
                        .to_string(),
                    )
                }
                10 => mapper.on_upstream_text(
                    &json!({
                        "type": "conversation.item.input_audio_transcription.completed",
                        "item_id": item,
                        "transcript": "done."
                    })
                    .to_string(),
                ),
                11 => mapper.on_upstream_text(
                    &json!({
                        "type": "conversation.item.input_audio_transcription.failed",
                        "item_id": item,
                        "error": { "code": "bad\ncode", "message": "oops\r\n".repeat(80) }
                    })
                    .to_string(),
                ),
                12 => mapper.on_upstream_text(
                    &json!({
                        "type": "error",
                        "error": { "code": "input_audio_buffer_commit_empty", "message": "empty" }
                    })
                    .to_string(),
                ),
                _ => mapper.on_upstream_text("{broken"),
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
                    Out::Upstream(text) => {
                        let _: Value = serde_json::from_str(&text).expect("valid upstream JSON");
                    }
                }
            }
        }
    }

    // Regression pin: retired item after stop never emits events even if deltas/completions arrive
    let mut m = Mapper::default();
    #[expect(clippy::let_underscore_must_use, reason = "only a panic fails this")]
    let _ =
        m.on_upstream_text(r#"{"type":"input_audio_buffer.speech_started","item_id":"retired_1"}"#);
    #[expect(clippy::let_underscore_must_use, reason = "only a panic fails this")]
    let _ = m.on_worker_text(r#"{"type":"stop"}"#);
    assert!(m
        .on_upstream_text(
            r#"{"type":"conversation.item.input_audio_transcription.delta","item_id":"retired_1","delta":"leak"}"#
        )
        .is_empty());
    assert!(m
        .on_upstream_text(
            r#"{"type":"conversation.item.input_audio_transcription.completed","item_id":"retired_1","transcript":"leak"}"#
        )
        .is_empty());
}
