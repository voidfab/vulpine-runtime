use realtime_stt_shim::mapper::{Mapper, Out, SessionConfig};
use serde_json::{json, Value};
use stt_shim_wire::wire;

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
        (self.next_u64() as usize) % bound
    }
}

#[test]
fn formal_realtime_frame_transcript_itemid_and_language_caps() {
    let mut rng = SplitMix64::new(0xF117_0301);
    let mut mapper = Mapper::default();

    let huge_audio = vec![0u8; wire::MAX_AUDIO_FRAME_BYTES + 4];
    let outs = mapper.on_worker_audio(&huge_audio);
    assert!(matches!(&outs[0], Out::Worker(m) if m.contains("\"type\":\"error\"")));

    let huge_ctrl = "x".repeat(wire::MAX_CONTROL_FRAME_BYTES + 1);
    let outs = mapper.on_worker_text(&huge_ctrl);
    assert!(matches!(&outs[0], Out::Worker(m) if m.contains("\"type\":\"error\"")));

    let huge_up = "y".repeat(wire::MAX_UPSTREAM_FRAME_BYTES + 1);
    let outs = mapper.on_upstream_text(&huge_up);
    assert!(matches!(&outs[0], Out::Worker(m) if m.contains("\"type\":\"error\"")));

    // Completed transcript MUST be bounded to 256 KiB on a valid UTF-8 boundary.
    let big_transcript = "🦀".repeat(70_000);
    let outs = mapper.on_upstream_text(
        &json!({
            "type": "conversation.item.input_audio_transcription.completed",
            "item_id": "item_big",
            "transcript": big_transcript
        })
        .to_string(),
    );
    let fin = outs
        .iter()
        .find_map(|o| match o {
            Out::Worker(s) if s.contains("\"type\":\"final\"") => Some(s),
            _ => None,
        })
        .expect("final frame");
    let v: Value = serde_json::from_str(fin).unwrap();
    let txt = v["text"].as_str().unwrap();
    assert!(txt.len() <= 256 * 1024);
    assert!(!txt.is_empty());

    // Oversized or control/bidi item_id is refused.
    for bad_id in [
        "a".repeat(257),
        "bad\nid".to_string(),
        "bad\x1bid".to_string(),
        "bad\u{202e}id".to_string(),
    ] {
        let outs = mapper.on_upstream_text(
            &json!({"type": "input_audio_buffer.speech_started", "item_id": bad_id}).to_string(),
        );
        assert!(matches!(&outs[0], Out::Worker(m) if m.contains("\"type\":\"error\"")));
    }

    // Invalid setlanguage tags never mutate session.update.
    for bad_lang in [
        "en\r\n",
        "-en",
        "en-",
        "en;rm",
        &"a".repeat(65),
        "en\u{202e}",
    ] {
        let outs =
            mapper.on_worker_text(&json!({"type": "setlanguage", "lang": bad_lang}).to_string());
        assert!(matches!(&outs[0], Out::Worker(m) if m.contains("\"type\":\"error\"")));
    }

    // SessionConfig sanitizes control chars & invalid language tags.
    let clean_mapper = Mapper::new(SessionConfig {
        language: Some("en\r\n".into()),
        model: Some("mdl\x1b[31m\u{202e}ok".into()),
    });
    let update: Value = serde_json::from_str(&clean_mapper.session_update()).unwrap();
    let tr = &update["session"]["audio"]["input"]["transcription"];
    assert!(tr.get("language").is_none());
    let model = tr["model"].as_str().unwrap();
    assert!(!model
        .chars()
        .any(|c| c.is_control() || wire::is_bidi_control(c)));

    // Randomized error secret/ANSI/bidi redaction.
    for i in 0..256 {
        let tok = format!("{}-{:012x}", "sk", rng.next_u64());
        let outs = mapper.on_upstream_text(
            &json!({
                "type": "error",
                "error": {
                    "code": "\x1b[31mfail\u{202e}",
                    "message": format!("{} s_{i} {tok} token=t_{i}", "Bearer")
                }
            })
            .to_string(),
        );
        let Out::Worker(ref s) = outs[0] else {
            panic!("expected worker error");
        };
        let v: Value = serde_json::from_str(s).unwrap();
        let msg = v["message"].as_str().unwrap();
        assert!(!msg.contains(&tok));
        assert!(!msg.contains(&format!("s_{i}")));
        assert!(!msg.contains(&format!("t_{i}")));
        assert!(!msg
            .chars()
            .any(|c| c.is_control() || wire::is_bidi_control(c)));
        let _ = rng.range(4);
    }
}

#[test]
fn formal_realtime_non_string_setlanguage_and_tag_guards() {
    let mut mapper = Mapper::new(SessionConfig {
        language: Some("en".into()),
        model: None,
    });
    for bad in [
        json!({"type": "setlanguage", "lang": 123}),
        json!({"type": "setlanguage", "lang": true}),
        json!({"type": "setlanguage", "lang": ["en"]}),
        json!({"type": "setlanguage", "lang": {"code": "en"}}),
        json!({"type": "setlanguage", "lang": "_en"}),
        json!({"type": "setlanguage", "lang": "en_"}),
        json!({"type": "setlanguage", "lang": "en--US"}),
    ] {
        let outs = mapper.on_worker_text(&bad.to_string());
        assert_eq!(outs.len(), 1);
        assert!(matches!(&outs[0], Out::Worker(m) if m.contains("\"type\":\"error\"")));
    }
    let update: Value = serde_json::from_str(&mapper.session_update()).unwrap();
    assert_eq!(
        update["session"]["audio"]["input"]["transcription"]["language"],
        "en"
    );
    let cleared = mapper.on_worker_text(r#"{"type":"setlanguage","lang":null}"#);
    assert_eq!(cleared.len(), 1);
    assert!(matches!(&cleared[0], Out::Upstream(_)));
}
