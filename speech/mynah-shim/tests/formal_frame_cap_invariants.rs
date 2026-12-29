use mynah_stt_shim::mapper::{Mapper, MapperConfig, Out};
use mynah_stt_shim::serve::ShimConfig;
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
fn formal_mynah_frame_oom_caps_and_stale_t0_invariants() {
    let mut mapper = Mapper::new(MapperConfig::default());

    let huge_audio = vec![0u8; wire::MAX_AUDIO_FRAME_BYTES + 4];
    let outs = mapper.on_worker_audio(&huge_audio);
    assert_eq!(outs.len(), 1);
    let Out::Worker(ref msg) = outs[0] else {
        panic!("expected worker error");
    };
    let v: Value = serde_json::from_str(msg).unwrap();
    assert_eq!(v["type"], "error");

    let huge_ctrl = "x".repeat(wire::MAX_CONTROL_FRAME_BYTES + 1);
    let outs = mapper.on_worker_text(&huge_ctrl);
    assert_eq!(outs.len(), 1);
    assert!(matches!(&outs[0], Out::Worker(m) if m.contains("\"type\":\"error\"")));

    let huge_up = "y".repeat(wire::MAX_UPSTREAM_FRAME_BYTES + 1);
    let outs = mapper.on_upstream_text(&huge_up);
    assert_eq!(outs.len(), 1);
    assert!(matches!(&outs[0], Out::Worker(m) if m.contains("\"type\":\"error\"")));

    #[expect(clippy::let_underscore_must_use, reason = "only a panic fails this")]
    let _ = mapper.on_worker_text(r#"{"type":"stop"}"#);
    for stale_frame in [
        r#"{"type":"delta","text":"stale","t0":-1.0}"#,
        r#"{"type":"delta","text":"stale","t0":1e400}"#,
        r#"{"type":"delta","text":"stale","t0":"0"}"#,
        r#"{"type":"delta","text":"stale","t0":true}"#,
        r#"{"type":"delta","text":"stale","t0":0.001}"#,
    ] {
        let outs = mapper.on_upstream_text(stale_frame);
        for out in &outs {
            let Out::Worker(msg) = out else {
                panic!("unexpected non-worker frame on {stale_frame}: {out:?}");
            };
            let v: Value = serde_json::from_str(msg).unwrap();
            assert_eq!(v["type"], "error", "stale bypass on {stale_frame}: {msg}");
        }
    }

    let fresh = mapper.on_upstream_text(r#"{"type":"delta","text":"fresh","t0":0.0}"#);
    assert_eq!(fresh.len(), 2);
}

#[test]
fn formal_mynah_query_smuggling_and_error_redaction_invariants() {
    let mut rng = SplitMix64::new(0xF117_0201);
    for smuggled in [
        "ws://127.0.0.1:8090/v1/audio/stream?%66ormat=s16le",
        "ws://127.0.0.1:8090/v1/audio/stream?%72ate=24000",
        "ws://127.0.0.1:8090/v1/audio/stream?model=a;format=s16le",
        "ws://127.0.0.1:8090/v1/audio/stream?a=1?b=2",
        "ws://127.0.0.1:8090/v1/audio/stream\u{202e}",
    ] {
        assert!(
            ShimConfig::new(smuggled, "en-US", MapperConfig::default()).is_err(),
            "smuggled upstream accepted: {smuggled:?}"
        );
    }
    for bad_lang in ["-en", "en-", &"a".repeat(65), "en_US", "en\r\n"] {
        assert!(
            ShimConfig::new(
                "ws://127.0.0.1:8090/v1/audio/stream",
                bad_lang,
                MapperConfig::default()
            )
            .is_err(),
            "bad language accepted: {bad_lang:?}"
        );
    }

    let mut mapper = Mapper::default();
    for i in 0..256 {
        let tok = format!("{}-{:012x}", "sk", rng.next_u64());
        let frame = json!({
            "type": "error",
            "code": "\x1b[31mauth\u{202e}",
            "message": format!("{} val_{i} {tok} api_key=k_{i}", "Bearer"),
        })
        .to_string();
        let outs = mapper.on_upstream_text(&frame);
        let Out::Worker(ref s) = outs[0] else {
            panic!("expected worker error");
        };
        let v: Value = serde_json::from_str(s).unwrap();
        let msg = v["message"].as_str().unwrap();
        assert!(!msg.contains(&tok));
        assert!(!msg.contains(&format!("val_{i}")));
        assert!(!msg.contains(&format!("k_{i}")));
        assert!(!msg
            .chars()
            .any(|c| c.is_control() || wire::is_bidi_control(c)));
    }

    let mut utf8_mapper = Mapper::default();
    let multi = "🦀".repeat(70_000);
    let outs =
        utf8_mapper.on_upstream_text(&json!({"type": "delta", "text": multi, "t0": 0}).to_string());
    assert!(!outs.is_empty());
    let done = utf8_mapper.on_upstream_text(r#"{"type":"done"}"#);
    if let Some(Out::Worker(s)) = done.first() {
        let v: Value = serde_json::from_str(s).unwrap();
        assert!(v["text"].as_str().unwrap().len() <= 256 * 1024);
    }
    let _ = rng.range(4);
}

#[test]
fn formal_mynah_query_delim_double_dash_and_empty_audio_invariants() {
    let cfg_q = ShimConfig::new(
        "ws://127.0.0.1:8090/v1/audio/stream?",
        "en-US",
        MapperConfig::default(),
    )
    .unwrap();
    assert_eq!(
        cfg_q.upstream,
        "ws://127.0.0.1:8090/v1/audio/stream?format=f32le&lang=en-US"
    );
    let cfg_amp = ShimConfig::new(
        "ws://127.0.0.1:8090/v1/audio/stream?model=a&",
        "en-US",
        MapperConfig::default(),
    )
    .unwrap();
    assert_eq!(
        cfg_amp.upstream,
        "ws://127.0.0.1:8090/v1/audio/stream?model=a&format=f32le&lang=en-US"
    );
    assert!(ShimConfig::new(
        "ws://127.0.0.1:8090/v1/audio/stream",
        "en--US",
        MapperConfig::default(),
    )
    .is_err());
    let mut mapper = Mapper::default();
    assert!(mapper.on_worker_audio(&[]).is_empty());
}
