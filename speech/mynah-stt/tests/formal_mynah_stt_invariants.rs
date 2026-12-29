use std::collections::VecDeque;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use mynah_stt_helper::adapter::{Adapter, AdapterConfig, Numbers};
use mynah_stt_helper::engine::{EngineError, Event, Stream};
use mynah_stt_helper::ffi::{self, FfiError, Model, Quant};
use mynah_stt_helper::itn;
use mynah_stt_helper::serve::require_dir;
use mynah_stt_helper::vad;
use mynah_stt_shim::mapper::MapperConfig;
use serde_json::Value;

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Clone)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        items[(self.next_u64() as usize) % items.len()]
    }

    fn weird_f64(&mut self) -> f64 {
        let edge = [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            0.0,
            -0.0,
            -1.5,
            0.32,
            1e300,
        ];
        if self.next_u64().is_multiple_of(2) {
            self.pick(&edge)
        } else {
            (self.next_u64() % 10_000) as f64 / 100.0
        }
    }
}

fn scratch_dir(label: &str) -> PathBuf {
    let seq = SCRATCH_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "vulpine-mynah-{label}-{}-{seq}",
        std::process::id()
    ));
    drop(fs::remove_dir_all(&dir));
    fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

#[derive(Debug, Default)]
struct FuzzStream {
    feeds: VecDeque<Result<Vec<Event>, EngineError>>,
    finishes: VecDeque<Result<Vec<Event>, EngineError>>,
    fail_reset: bool,
}

impl Stream for FuzzStream {
    fn feed(&mut self, _samples: &[f32], events: &mut Vec<Event>) -> Result<(), EngineError> {
        match self.feeds.pop_front().unwrap_or(Ok(Vec::new())) {
            Ok(ev) => {
                events.extend(ev);
                Ok(())
            }
            Err(err) => Err(err),
        }
    }

    fn finish(&mut self, events: &mut Vec<Event>) -> Result<(), EngineError> {
        match self.finishes.pop_front().unwrap_or(Ok(Vec::new())) {
            Ok(ev) => {
                events.extend(ev);
                Ok(())
            }
            Err(err) => Err(err),
        }
    }

    fn reset(&mut self) -> Result<(), EngineError> {
        if self.fail_reset {
            Err(EngineError { call: "reset" })
        } else {
            Ok(())
        }
    }
}

#[test]
fn formal_itn_digits_adversarial_and_idempotence_320() {
    let mut rng = SplitMix64(0x5110_17A0_0000_0001);
    let tokens = [
        "zero",
        "one",
        "two",
        "three",
        "seven",
        "nine",
        "ten",
        "twelve",
        "nineteen",
        "twenty",
        "thirty",
        "forty-four",
        "hundred",
        "thousand",
        "million",
        "and",
        "oh",
        "am",
        "pm",
        "a.m.",
        "p.m.",
        "a",
        "m",
        "percent",
        "minutes",
        "seconds",
        "September",
        "May",
        "third",
        "twenty-first",
        "thirtieth",
        "---",
        "twenty--one",
        "one-hundred-million-thousand",
        "\"",
        ",",
        ".",
        "Ünïcode",
        "\u{202e}evil",
        "\0nul",
        "🦊",
        "hello",
    ];
    let seps = [" ", "  ", "\t", "\n", ""];
    for _ in 0..320 {
        let len = (rng.next_u64() as usize) % 14;
        let mut s = String::new();
        if rng.next_u64().is_multiple_of(3) {
            s.push_str(rng.pick(&seps));
        }
        for i in 0..len {
            if i > 0 {
                s.push_str(rng.pick(&seps));
            }
            s.push_str(rng.pick(&tokens));
        }
        let once = itn::digits(&s);
        let twice = itn::digits(&once);
        assert_eq!(once, twice, "ITN must be idempotent for input {s:?}");
    }
}

#[test]
fn formal_adapter_state_machine_and_wire_safety_320() {
    let mut rng = SplitMix64(0x5111_ADA9_0000_0002);
    let controls = [
        r#"{"type":"getstatus"}"#,
        r#"{"type":"stop"}"#,
        r#"{"type":"setlanguage","language":"en"}"#,
        r#"{"type":"unknown"}"#,
        "not-json",
        "",
        "{}",
        r#"{"type":123}"#,
    ];
    let texts = [
        "",
        "   ",
        "seven forty four pm",
        "twenty twenty six",
        "\"quoted\\line\"\n\u{202e}bidi\0nul",
        "nine percent",
        "🦊 unicode",
    ];
    for trial in 0..320u32 {
        let mut stream = FuzzStream {
            fail_reset: rng.next_u64().is_multiple_of(7),
            ..FuzzStream::default()
        };
        for _ in 0..8 {
            let res = if rng.next_u64().is_multiple_of(6) {
                Err(EngineError { call: "feed" })
            } else {
                let mut ev = Vec::new();
                if rng.next_u64().is_multiple_of(2) {
                    ev.push(Event::Delta {
                        text: rng.pick(&texts).to_string(),
                        t0: rng.weird_f64(),
                        t1: rng.weird_f64(),
                    });
                }
                if rng.next_u64().is_multiple_of(3) {
                    ev.push(Event::Eou { t: rng.weird_f64() });
                }
                Ok(ev)
            };
            stream.feeds.push_back(res);
            stream
                .finishes
                .push_back(if rng.next_u64().is_multiple_of(5) {
                    Err(EngineError { call: "finish" })
                } else {
                    Ok(vec![Event::Delta {
                        text: rng.pick(&texts).to_string(),
                        t0: rng.weird_f64(),
                        t1: rng.weird_f64(),
                    }])
                });
        }
        let numbers = if trial.is_multiple_of(2) {
            Numbers::Digits
        } else {
            Numbers::Spoken
        };
        let gap = if trial.is_multiple_of(3) { 0 } else { 160 };
        let mut adapter = Adapter::new(
            stream,
            AdapterConfig {
                mapper: MapperConfig {
                    text_gap_ms: gap,
                    max_utterance_ms: gap.saturating_mul(3),
                },
                numbers,
            },
        );
        let mut max_utt_id = 0u64;
        for _ in 0..10 {
            let frames = if rng.next_u64().is_multiple_of(3) {
                adapter.on_worker_text(rng.pick(&controls))
            } else {
                let mut pcm = Vec::new();
                match rng.next_u64() % 4 {
                    0 => {}
                    1 => pcm.extend_from_slice(&[1, 2, 3]), // odd non-4-aligned bytes
                    2 => {
                        for f in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0, 1e-40] {
                            pcm.extend_from_slice(&f.to_le_bytes());
                        }
                    }
                    _ => pcm.resize(1920 * 4, 0u8),
                }
                adapter.on_worker_audio(&pcm)
            };
            for raw in frames {
                let v: Value = serde_json::from_str(&raw).expect("valid JSON worker frame");
                let ty = v.get("type").and_then(Value::as_str).expect("frame type");
                assert!(
                    matches!(ty, "ready" | "status" | "interim" | "final" | "error"),
                    "unexpected worker frame type {ty:?}"
                );
                if let Some(id) = v.get("utteranceId").and_then(Value::as_u64) {
                    assert!(
                        id >= max_utt_id,
                        "utteranceId regressed: {id} < {max_utt_id}"
                    );
                    max_utt_id = id;
                }
            }
        }
    }
}

#[test]
fn formal_vad_overlay_symlink_oversize_and_malformed_json_256() {
    let root = scratch_dir("vad-sec");
    let silero = root.join("silero");
    fs::create_dir_all(&silero).expect("mkdir silero");
    let orig_json = r#"{"vad":{"min_silence_ms":100,"threshold":0.5}}"#;
    fs::write(silero.join("mynah.json"), orig_json).expect("write json");
    fs::write(silero.join("model.safetensors"), b"weights").expect("write weights");

    // 1. Symlink overlay dir must be refused and target never modified
    #[cfg(unix)]
    {
        use std::os::unix::fs::{symlink, PermissionsExt};
        let scratch = root.join("scratch-sym");
        let victim = root.join("victim");
        fs::create_dir_all(&scratch).expect("mkdir scratch");
        fs::create_dir_all(&victim).expect("mkdir victim");
        let overlay_link = scratch.join("silero-min-silence-400ms");
        symlink(&victim, &overlay_link).expect("symlink overlay");
        let err = vad::with_min_silence(&silero, 400, &scratch).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert!(!victim.join("mynah.json").exists());
        assert!(!victim.join("model.safetensors").exists());

        // 2. Legitimate overlay gets 0o700 dir and 0o600 files, original untouched
        let scratch_ok = root.join("scratch-ok");
        let out = vad::with_min_silence(&silero, 400, &scratch_ok).expect("valid overlay");
        let dir_mode = fs::metadata(&out).expect("stat dir").permissions().mode() & 0o777;
        let json_mode = fs::metadata(out.join("mynah.json"))
            .expect("stat json")
            .permissions()
            .mode()
            & 0o777;
        let w_mode = fs::metadata(out.join("model.safetensors"))
            .expect("stat weights")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(dir_mode, 0o700);
        assert_eq!(json_mode, 0o600);
        assert_eq!(w_mode, 0o600);
        assert_eq!(
            fs::read_to_string(silero.join("mynah.json")).unwrap(),
            orig_json
        );
    }

    // 3. Oversized mynah.json (>1 MiB) is rejected
    let big_dir = root.join("silero-big");
    fs::create_dir_all(&big_dir).expect("mkdir big");
    let huge = vec![b' '; 1024 * 1024 + 64];
    fs::write(big_dir.join("mynah.json"), &huge).expect("write huge");
    let err = vad::with_min_silence(&big_dir, 400, &root.join("scratch-big")).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);

    // 4. 256 malformed/adversarial JSON payloads never panic
    let mut rng = SplitMix64(0x5112_7AD0_0000_0003);
    let bad_payloads = [
        "",
        "{",
        "null",
        "[]",
        r#"{"vad":null}"#,
        r#"{"vad":[]}"#,
        r#"{"vad":123}"#,
        r#"{"other":{"min_silence_ms":100}}"#,
        "{\"vad\":\"str\"}",
    ];
    let fuzz_dir = root.join("silero-fuzz");
    fs::create_dir_all(&fuzz_dir).expect("mkdir fuzz");
    for _ in 0..256 {
        let payload = if rng.next_u64().is_multiple_of(2) {
            rng.pick(&bad_payloads).as_bytes().to_vec()
        } else {
            let n = (rng.next_u64() as usize) % 64;
            (0..n).map(|_| (rng.next_u64() & 0xff) as u8).collect()
        };
        fs::write(fuzz_dir.join("mynah.json"), &payload).expect("write fuzz json");
        let res = vad::with_min_silence(&fuzz_dir, 400, &root.join("scratch-fuzz"));
        assert!(res.is_err());
    }
    drop(fs::remove_dir_all(&root));
}

#[test]
fn formal_ffi_and_require_dir_boundaries() {
    let ver = ffi::version();
    assert!(!ver.is_empty());

    let err = Model::load(Path::new("bad\0path"), Quant::Int8).unwrap_err();
    assert!(matches!(err, FfiError::Argument { .. }));

    let root = scratch_dir("ffi-dir");
    let missing = root.join("does-not-exist");
    assert!(require_dir(&missing, "model directory").is_err());
    assert!(matches!(
        Model::load(&missing, Quant::Int8),
        Err(FfiError::Load { .. })
    ));

    let file_path = root.join("regular-file");
    fs::write(&file_path, b"x").expect("write file");
    assert!(require_dir(&file_path, "model directory").is_err());
    assert!(require_dir(&root, "model directory").is_ok());
    drop(fs::remove_dir_all(&root));
}
