//! Randomized adversarial formal invariants for `coreml_stt`.

use std::collections::BTreeMap;

use anyhow::Result;
use coreml_stt::chunk::{
    actual_overlap, decode_with_zero_token_retry, find_gaps, has_speech, merge_aligned,
    merge_at_seam, plan_windows, plan_windows_silence_aligned, repair_window, seam_time_s,
    splice_gap, tokens_in_gap, TranscriptGap, Window, ENERGY_FRAME_SAMPLES, MIN_OVERLAP_SAMPLES,
    OVERLAP_SAMPLES, WINDOW_SAMPLES,
};
use coreml_stt::commit::{words_from_tokens, TimedWord, WordCommitter};
use coreml_stt::decode::{tdt_greedy, TdtConfig, TdtSteps};
use coreml_stt::serve::{
    parse_line, pcm_f32le_samples, ready_line, reply_line, serve_loop, AudioReader, AudioSource,
    ServeError, ServeLine, WindowDecoder, MAX_PCM_F32LE_BYTES, SERVE_SAMPLE_RATE,
};
use coreml_stt::vocab::{detokenise, Vocab};
use coreml_stt::{BundlePaths, TokenSpan, Transcript};
use serde_json::{json, Value};
use vulpine_helper_manifest::best_effort;

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn range(&mut self, lo: usize, hi: usize) -> usize {
        if hi <= lo {
            return lo;
        }
        lo + (self.next_u64() as usize % (hi - lo))
    }

    fn tricky_f32(&mut self) -> f32 {
        match self.next_u64() % 12 {
            0 => f32::NAN,
            1 => f32::INFINITY,
            2 => f32::NEG_INFINITY,
            3 => -0.0,
            4 => 0.0,
            5 => f32::MAX,
            6 => f32::MIN,
            7 => -1.5,
            8 => 1e20,
            _ => ((self.next_u64() % 100_000) as f32) / 1000.0 - 5.0,
        }
    }
}

#[test]
fn formal_plan_windows_coverage_and_overflow_invariants() {
    let mut rng = SplitMix64::new(0xC0DE_0001);
    for _ in 0..512 {
        let window = rng.range(16, 4096);
        let overlap = rng.range(0, window);
        let n = rng.range(0, window * 6 + 37);
        let ws = plan_windows(n, window, overlap);
        assert!(!ws.is_empty());
        assert_eq!(ws[0].start_sample, 0);
        assert_eq!(ws.last().unwrap().end_sample(), n);
        for w in &ws {
            assert!(w.len <= window);
            assert!(w.end_sample() <= n);
        }
        for pair in ws.windows(2) {
            assert!(pair[1].start_sample > pair[0].start_sample);
            assert!(pair[1].start_sample <= pair[0].end_sample());
            assert_eq!(actual_overlap(&pair[0], &pair[1]), overlap);
        }
    }
    // Regression: start + window overflow near usize::MAX must not panic.
    let edge = plan_windows(usize::MAX, usize::MAX - 1, 0);
    assert_eq!(edge.len(), 2);
    assert_eq!(edge[0].len, usize::MAX - 1);
    assert_eq!(edge[1].start_sample, usize::MAX - 1);
    assert_eq!(edge[1].len, 1);
    let huge = Window {
        start_sample: usize::MAX - 5,
        len: 100,
    };
    assert_eq!(huge.end_sample(), usize::MAX);
}

#[test]
fn formal_silence_aligned_and_speech_resist_nan_inf_pcm() {
    let mut rng = SplitMix64::new(0xC0DE_0002);
    let window = MIN_OVERLAP_SAMPLES * 3;
    let overlap = MIN_OVERLAP_SAMPLES + 1600;
    for _ in 0..256 {
        let len = window + rng.range(1, window);
        let mut pcm = vec![0.0f32; len];
        let mode = rng.next_u64() % 4;
        for (idx, s) in pcm.iter_mut().enumerate() {
            *s = match mode {
                0 => {
                    if idx.is_multiple_of(31) {
                        f32::NAN
                    } else {
                        0.2
                    }
                }
                1 => {
                    if idx.is_multiple_of(29) {
                        f32::INFINITY
                    } else {
                        0.1
                    }
                }
                2 => {
                    if idx.is_multiple_of(17) {
                        1e30
                    } else {
                        0.0
                    }
                }
                _ => ((rng.next_u64() % 2000) as f32 / 1000.0) - 1.0,
            };
        }
        let ws = plan_windows_silence_aligned(&pcm, window, overlap);
        assert_eq!(ws[0].start_sample, 0);
        assert_eq!(ws.last().unwrap().end_sample(), len);
        for pair in ws.windows(2) {
            assert!(pair[1].start_sample > pair[0].start_sample);
            assert!(actual_overlap(&pair[0], &pair[1]) >= MIN_OVERLAP_SAMPLES);
        }
        let _ = has_speech(&pcm[..ENERGY_FRAME_SAMPLES * 4]);
    }
    // Regression: leading NaN in silence search band must fall back to nominal hop.
    let mut nan_pcm = vec![0.25f32; window + 10_000];
    nan_pcm[window - overlap - 2000] = f32::NAN;
    let ws = plan_windows_silence_aligned(&nan_pcm, window, overlap);
    assert_eq!(ws[1].start_sample, window - overlap);
}

#[test]
fn formal_gap_and_merge_invariants_under_adversarial_timestamps() {
    let mut rng = SplitMix64::new(0xC0DE_0003);
    let win = Window {
        start_sample: WINDOW_SAMPLES - OVERLAP_SAMPLES,
        len: WINDOW_SAMPLES,
    };
    let words = [" fox", " nine", " check", "ing", ".", " ", "42"];
    for _ in 0..512 {
        let na = rng.range(0, 10);
        let nb = rng.range(0, 10);
        let mut a: Vec<TokenSpan> = (0..na)
            .map(|_| TokenSpan {
                text: words[rng.range(0, words.len())].to_string(),
                start_s: rng.tricky_f32(),
                end_s: rng.tricky_f32(),
                prob: rng.tricky_f32(),
            })
            .collect();
        let b: Vec<TokenSpan> = (0..nb)
            .map(|_| TokenSpan {
                text: words[rng.range(0, words.len())].to_string(),
                start_s: rng.tricky_f32(),
                end_s: rng.tricky_f32(),
                prob: rng.tricky_f32(),
            })
            .collect();
        let mut a_seam = a.clone();
        merge_at_seam(&mut a_seam, b.clone(), seam_time_s(&win, OVERLAP_SAMPLES));
        merge_aligned(&mut a, b.clone(), &win, OVERLAP_SAMPLES);

        let gaps = find_gaps(&a, &[win], rng.tricky_f32());
        for g in &gaps {
            assert!(g.start_s.is_finite() && g.end_s.is_finite());
            assert!(g.end_s > g.start_s);
            let rw = repair_window(g, WINDOW_SAMPLES * 2, WINDOW_SAMPLES);
            assert!(rw.end_sample() <= WINDOW_SAMPLES * 2);
            let inside = tokens_in_gap(&b, g, "fox", "check");
            let mut copy = a.clone();
            let inserted = splice_gap(&mut copy, g, &inside);
            assert_eq!(copy.len(), a.len() + inserted);
            if inserted > 0 {
                let slice = &copy[g.at..g.at + inserted];
                for pair in slice.windows(2) {
                    assert!(pair[0].start_s <= pair[1].start_s);
                }
                for tok in slice {
                    assert!(tok.start_s >= g.start_s && tok.end_s <= g.end_s);
                }
            }
        }
    }
    // Regression: NaN timestamps never create a NaN TranscriptGap, and NaN gap never splices.
    let nan_toks = vec![
        TokenSpan {
            text: " a".into(),
            start_s: 0.0,
            end_s: f32::NAN,
            prob: 1.0,
        },
        TokenSpan {
            text: " b".into(),
            start_s: 5.0,
            end_s: 5.5,
            prob: 1.0,
        },
    ];
    assert!(find_gaps(&nan_toks, &[win], 1.5).is_empty());
    let mut target = nan_toks.clone();
    let bad_gap = TranscriptGap {
        at: 1,
        start_s: f32::NAN,
        end_s: 5.0,
        at_seam: false,
        seam_s: None,
    };
    assert_eq!(splice_gap(&mut target, &bad_gap, &nan_toks), 0);
}

struct FuzzJoint {
    n: usize,
    rng: SplitMix64,
    blank: u32,
    calls: usize,
}

impl TdtSteps for FuzzJoint {
    fn n_frames(&self) -> usize {
        self.n
    }
    fn reset(&mut self) -> Result<()> {
        Ok(())
    }
    fn predict(&mut self, _token: u32) -> Result<()> {
        Ok(())
    }
    fn joint(&mut self, t: usize) -> Result<(u32, u32, f32)> {
        assert!(t < self.n);
        self.calls += 1;
        let tok = if self.rng.next_u64().is_multiple_of(3) {
            self.blank
        } else {
            (self.rng.next_u64() % 16) as u32
        };
        let dur = match self.rng.next_u64() % 10 {
            0 => u32::MAX,
            1..=4 => 0,
            d => d as u32,
        };
        Ok((tok, dur, self.rng.tricky_f32()))
    }
}

#[test]
fn formal_tdt_greedy_termination_and_overflow_invariants() {
    let mut rng = SplitMix64::new(0xC0DE_0004);
    for _ in 0..512 {
        let n = rng.range(0, 64);
        let max_sym = rng.range(0, 12);
        let cfg = TdtConfig {
            blank_id: 99,
            max_symbols_per_frame: max_sym,
        };
        let mut backend = FuzzJoint {
            n,
            rng: SplitMix64::new(rng.next_u64()),
            blank: cfg.blank_id,
            calls: 0,
        };
        let emits = tdt_greedy(&mut backend, &cfg).expect("tdt terminates");
        let bound = n.saturating_mul(max_sym.max(1));
        assert!(backend.calls <= bound);
        for e in &emits {
            assert_ne!(e.token, cfg.blank_id);
            assert!(e.frame < n);
            assert!(e.end_frame >= e.frame);
        }
        for pair in emits.windows(2) {
            assert!(pair[0].frame <= pair[1].frame);
        }
    }
}

#[test]
fn formal_committer_and_words_from_tokens_resist_nan_and_inf() {
    let mut rng = SplitMix64::new(0xC0DE_0005);
    let pieces = [" fox", " nine", " radio", "check", " ", "", "\u{2581}ok"];
    for _ in 0..512 {
        let tau = if rng.next_u64().is_multiple_of(2) {
            0.0
        } else {
            0.7
        };
        let mut committer = WordCommitter::with_min_word_prob(tau);
        let mut prev_len = 0usize;
        for step in 0..4 {
            let count = rng.range(0, 10);
            let toks: Vec<TokenSpan> = (0..count)
                .map(|_| TokenSpan {
                    text: pieces[rng.range(0, pieces.len())].to_string(),
                    start_s: rng.tricky_f32(),
                    end_s: rng.tricky_f32(),
                    prob: rng.tricky_f32(),
                })
                .collect();
            let words = words_from_tokens(&toks);
            for w in &words {
                assert!(w.start_ms <= w.end_ms);
                assert!(w.prob.is_finite());
                assert!(!w.text.is_empty());
            }
            let limit = rng.next_u64() % 10_000;
            let _ = committer.commit(limit, step == 3, &words);
            assert!(committer.len() >= prev_len);
            prev_len = committer.len();
        }
        let all = committer.committed();
        for (i, pair) in all.windows(2).enumerate() {
            assert_eq!(pair[0].index, i as u64);
            assert!(pair[0].end_ms <= pair[1].start_ms);
            assert!(pair[1].start_ms < pair[1].end_ms);
        }
    }
    // Regression: NaN prob must not bypass min_word_prob holdback, and Inf timestamp must not wedge committer.
    let mut c = WordCommitter::with_min_word_prob(0.7);
    let nan_word = vec![TimedWord {
        text: "unsure".into(),
        start_ms: 0,
        end_ms: 100,
        prob: f32::NAN,
    }];
    assert!(c.commit(1000, false, &nan_word).is_empty());
    let inf_toks = vec![
        TokenSpan {
            text: " a".into(),
            start_s: f32::INFINITY,
            end_s: f32::INFINITY,
            prob: 1.0,
        },
        TokenSpan {
            text: " b".into(),
            start_s: 1.0,
            end_s: 1.5,
            prob: 1.0,
        },
    ];
    let w = words_from_tokens(&inf_toks);
    assert_eq!(w[0].start_ms, 0);
    assert_eq!(w[0].end_ms, 0);
    assert_eq!(w[1].end_ms, 1500);
}

#[test]
fn formal_vocab_and_bundle_path_traversal_invariants() {
    let mut rng = SplitMix64::new(0xC0DE_0006);
    for _ in 0..512 {
        let n = rng.range(0, 32);
        let mut map = BTreeMap::new();
        for i in 0..n {
            map.insert(i.to_string(), format!("\u{2581}w{i}"));
        }
        let v = Vocab::from_map(map).expect("valid contiguous vocab");
        assert_eq!(v.len(), n);
        assert_eq!(v.blank_id() as usize, n);
        assert_eq!(v.joint_token_logits(), n + 1);
        assert_eq!(v.piece(v.blank_id()), None);
        if n > 0 {
            let joined = detokenise((0..n as u32).filter_map(|id| v.piece(id)));
            assert!(!joined.contains('\u{2581}'));
        }
    }
    // Regression: non-canonical duplicate keys ("0" + "00" or "+0") must be rejected.
    for bad_key in ["00", "+0", " 0", "-1", "99"] {
        let mut m = BTreeMap::new();
        m.insert("0".into(), "a".into());
        m.insert(bad_key.into(), "b".into());
        assert!(Vocab::from_map(m).is_err(), "accepted bad key {bad_key:?}");
    }
    // Path traversal guard on VULPINE_COREML_STT_ENCODER.
    let bad_names = [
        "",
        ".",
        "..",
        "../encoder.mlmodelc",
        "a/b",
        "a\\b",
        "enc\0.mlmodelc",
        "/etc/passwd",
    ];
    for name in bad_names {
        assert!(
            BundlePaths::validate_encoder_name(name).is_err(),
            "{name:?}"
        );
    }
    for _ in 0..512 {
        let mut name = String::new();
        let len = rng.range(1, 24);
        for _ in 0..len {
            let ch = match rng.next_u64() % 8 {
                0 => '/',
                1 => '\\',
                2 => '\0',
                3 => '.',
                _ => (b'a' + (rng.next_u64() % 26) as u8) as char,
            };
            name.push(ch);
        }
        let should_fail = name == "." || name == ".." || name.contains(['/', '\\', '\0']);
        assert_eq!(
            BundlePaths::validate_encoder_name(&name).is_err(),
            should_fail
        );
    }
}

struct NoopAudio;
impl AudioReader for NoopAudio {
    fn read(&mut self, _source: &AudioSource) -> Result<Vec<f32>, ServeError> {
        Ok(vec![0.0; 160])
    }
}
struct NoopDec;
impl WindowDecoder for NoopDec {
    fn decode(&mut self, _pcm: &[f32]) -> Result<Transcript> {
        Ok(Transcript {
            text: "ok".into(),
            tokens: vec![],
        })
    }
}

#[test]
fn formal_serve_protocol_and_pcm_bounds_invariants() {
    let mut rng = SplitMix64::new(0xC0DE_0007);
    for _ in 0..512 {
        let line = match rng.next_u64() % 8 {
            0 => r#"{"id":1,"wav_path":"","sample_rate":16000}"#.to_string(),
            1 => "{\"id\":1,\"pcm_f32le_path\":\"a\\u0000b\",\"sample_rate\":16000}".to_string(),
            2 => format!(
                r#"{{"id":1,"wav_path":"a.wav","sample_rate":{}}}"#,
                rng.next_u64() % 96000
            ),
            3 => r#"{"id":[1,2],"wav_path":"a.wav","sample_rate":16000}"#.to_string(),
            4 => r#"{"op":"quit"}"#.to_string(),
            5 => r#"{"op":"other"}"#.to_string(),
            6 => "{malformed".to_string(),
            _ => format!(
                r#"{{"id":"r{}","wav_path":"ok.wav","sample_rate":{SERVE_SAMPLE_RATE}}}"#,
                rng.next_u64()
            ),
        };
        match parse_line(&line) {
            Ok(ServeLine::Quit) => assert!(line.contains("quit")),
            Ok(ServeLine::Decode { id, source }) => {
                assert!(id.is_string() || id.is_number());
                let p = match source {
                    AudioSource::Wav(p) | AudioSource::PcmF32le(p) => p,
                };
                assert!(!p.as_os_str().is_empty());
                assert!(!p.to_string_lossy().contains('\0'));
            }
            Err(_) => {}
        }
    }
    // Non-finite durations in ready_line / reply_line never emit JSON null.
    let tr = Transcript {
        text: " hi ".into(),
        tokens: vec![],
    };
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0] {
        let r = ready_line(bad);
        assert_eq!(r["load_ms"], json!(0.0));
        let rep = reply_line(&Value::from(1), &tr, bad, bad);
        assert_eq!(rep["decode_ms"], json!(0.0));
        assert_eq!(rep["audio_s"], json!(0.0));
    }
    // PCM sample framing: rejects non-multiple-of-4, NaN/Inf, and oversized buffers.
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(
            pcm_f32le_samples(&bad.to_le_bytes()).unwrap_err().kind,
            "audio_unreadable"
        );
    }
    assert_eq!(
        pcm_f32le_samples(&[0u8; 3]).unwrap_err().kind,
        "audio_unreadable"
    );
    assert_eq!(
        pcm_f32le_samples(&vec![0u8; MAX_PCM_F32LE_BYTES + 4])
            .unwrap_err()
            .kind,
        "audio_unreadable"
    );
    // Zero-token retry terminates cleanly even when decoder returns empty on silent/loud audio.
    let silent = vec![0.0f32; 100_000];
    let (toks, extra) = decode_with_zero_token_retry(&silent, 0.0, &mut |_, _| Ok(vec![])).unwrap();
    assert!(toks.is_empty() && extra == 0);
    // Serve loop handles bad lines + quit without crashing.
    let mut out = Vec::new();
    let sum = serve_loop(
        "bad\n{\"id\":1,\"wav_path\":\"\",\"sample_rate\":16000}\n{\"op\":\"quit\"}\n".as_bytes(),
        &mut out,
        &mut NoopDec,
        &mut NoopAudio,
    )
    .unwrap();
    assert!(sum.quit && sum.errors == 2 && sum.decoded == 0);
}

#[test]
fn formal_nonfinite_energy_prob_clamping_serve_bounds_vocab_and_strides() {
    let mut rng = SplitMix64::new(0xC0DE_0063);

    // 1. has_speech rejects silent PCM poisoned with Inf / -Inf / NaN / 1e30 overflow.
    for _ in 0..256 {
        let mut pcm = vec![0.0f32; ENERGY_FRAME_SAMPLES * 2];
        let pos = rng.range(0, pcm.len());
        pcm[pos] = match rng.next_u64() % 4 {
            0 => f32::INFINITY,
            1 => f32::NEG_INFINITY,
            2 => f32::NAN,
            _ => 1e30,
        };
        assert!(
            !has_speech(&pcm),
            "non-finite/overflow sample poisoned has_speech"
        );
    }

    // 2. tokens_in_gap returns empty on non-finite gap bounds.
    let sample_tok = vec![TokenSpan {
        text: " hi".into(),
        start_s: 1.0,
        end_s: 1.2,
        prob: 0.9,
    }];
    for (s, e) in [
        (f32::NEG_INFINITY, f32::INFINITY),
        (f32::NAN, 5.0),
        (1.0, f32::NAN),
        (5.0, 1.0),
    ] {
        let g = TranscriptGap {
            at: 0,
            start_s: s,
            end_s: e,
            at_seam: false,
            seam_s: None,
        };
        assert!(tokens_in_gap(&sample_tok, &g, "", "").is_empty());
    }

    // 3. WordCommitter sanitizes NaN/Inf/out-of-range min_word_prob and words_from_tokens clamps probs to [0, 1].
    for _ in 0..256 {
        let raw_tau = rng.tricky_f32();
        let mut c = WordCommitter::with_min_word_prob(raw_tau);
        let toks = vec![TokenSpan {
            text: " ok".into(),
            start_s: 0.1,
            end_s: 0.2,
            prob: rng.tricky_f32(),
        }];
        let words = words_from_tokens(&toks);
        assert_eq!(words.len(), 1);
        assert!(words[0].prob.is_finite() && (0.0..=1.0).contains(&words[0].prob));
        let _ = c.commit(1_000, false, &words);
    }

    // 4. ready_line / reply_line never emit null for huge finite f64s (f64::MAX / 1e308).
    let tr = Transcript {
        text: "ok".into(),
        tokens: vec![],
    };
    for huge in [f64::MAX, 1e308, f64::MIN, f64::NAN, f64::INFINITY] {
        assert!(ready_line(huge)["load_ms"].is_f64());
        let rep = reply_line(&Value::from(1), &tr, huge, huge);
        assert!(rep["decode_ms"].is_f64());
        assert!(rep["audio_s"].is_f64());
    }

    // 5. serve_loop rejects oversized lines and invalid UTF-8 cleanly without OOM or stopping.
    let mut input = vec![b'a'; coreml_stt::serve::MAX_SERVE_LINE_BYTES + 64];
    input.push(b'\n');
    input.extend_from_slice(b"\xff\xfe\n");
    input.extend_from_slice(b"{\"id\":7,\"wav_path\":\"ok.wav\",\"sample_rate\":16000}\n");
    input.extend_from_slice(b"{\"op\":\"quit\"}\n");
    let mut out = Vec::new();
    let sum = serve_loop(&input[..], &mut out, &mut NoopDec, &mut NoopAudio).unwrap();
    assert!(sum.quit && sum.requests == 3 && sum.errors == 2 && sum.decoded == 1);

    // 6. Vocab::load rejects directories and oversized files.
    let tmp = std::env::temp_dir().join(format!("formal_stt_{}", std::process::id()));
    best_effort::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    assert!(Vocab::load(&tmp).is_err());
    best_effort::remove_dir_all(&tmp);

    // 7. checked_strided_extent rejects negative dims, negative strides, rank mismatch, and overflows.
    #[cfg(target_os = "macos")]
    {
        use coreml_stt::coreml::checked_strided_extent;
        assert_eq!(checked_strided_extent(&[1, 10], &[10, 1]), Some(10));
        assert_eq!(checked_strided_extent(&[0, 10], &[10, 1]), Some(0));
        assert_eq!(checked_strided_extent(&[-1, 10], &[10, 1]), None);
        assert_eq!(checked_strided_extent(&[2, 10], &[10, -1]), None);
        assert_eq!(checked_strided_extent(&[2, 10], &[10]), None);
        assert_eq!(
            checked_strided_extent(&[isize::MAX, 2], &[isize::MAX, 1]),
            None
        );
        for _ in 0..512 {
            let d0 = rng.next_u64() as isize;
            let d1 = rng.next_u64() as isize;
            let s0 = rng.next_u64() as isize;
            let s1 = rng.next_u64() as isize;
            if let Some(ext) = checked_strided_extent(&[d0, d1], &[s0, s1]) {
                assert!(d0 >= 0 && d1 >= 0 && s0 >= 0 && s1 >= 0);
                if d0 == 0 || d1 == 0 {
                    assert_eq!(ext, 0);
                } else {
                    assert!(ext >= 1);
                }
            }
        }
    }
}

#[test]
fn formal_path_traversal_utf8_bounds_and_audio_hardening() {
    use coreml_stt::serve::{MAX_SERVE_ID_BYTES, MAX_SERVE_PATH_BYTES};
    use coreml_stt::vocab::truncate_utf8;

    let mut rng = SplitMix64::new(0xC0DE_1160);

    // 1. serve::parse_line rejects traversal, control, bidi, overlong paths, and overlong/control ids.
    const BIDI: &[char] = &[
        '\u{061C}', '\u{200E}', '\u{200F}', '\u{2028}', '\u{2029}', '\u{202E}', '\u{2066}',
    ];
    for trial in 0..384 {
        let bad_path = match trial % 6 {
            0 => format!("../escape_{trial}.wav"),
            1 => format!("sub/../../etc/clip_{trial}.wav"),
            2 => format!("clip_{trial}\x1b[31m.wav"),
            3 => format!("clip_{trial}{}.wav", BIDI[rng.range(0, BIDI.len())]),
            4 => format!("{}.wav", "a".repeat(MAX_SERVE_PATH_BYTES + 1)),
            _ => format!("clip\n{trial}.wav"),
        };
        let key = if trial % 2 == 0 {
            "wav_path"
        } else {
            "pcm_f32le_path"
        };
        let line = json!({
            "id": format!("req-{trial}"),
            key: bad_path,
            "sample_rate": SERVE_SAMPLE_RATE,
        })
        .to_string();
        assert!(
            parse_line(&line).is_err(),
            "trial {trial}: adversarial serve path must fail closed"
        );
    }

    let huge_id_line = json!({
        "id": "x".repeat(MAX_SERVE_ID_BYTES + 1),
        "wav_path": "ok.wav",
        "sample_rate": SERVE_SAMPLE_RATE,
    })
    .to_string();
    assert!(parse_line(&huge_id_line).is_err());

    let ctrl_id_line = json!({
        "id": "bad\nid",
        "wav_path": "ok.wav",
        "sample_rate": SERVE_SAMPLE_RATE,
    })
    .to_string();
    assert!(parse_line(&ctrl_id_line).is_err());

    // 2. BundlePaths::validate_encoder_name rejects control, bidi, and >255-byte names.
    assert!(BundlePaths::validate_encoder_name(&"e".repeat(256)).is_err());
    assert!(BundlePaths::validate_encoder_name("enc\x1b.mlmodelc").is_err());
    assert!(BundlePaths::validate_encoder_name("enc\u{202e}.mlmodelc").is_err());

    // 3. BundlePaths::resolve rejects wrong entry types (file where model dir expected, dir where vocab file expected).
    let root = std::env::temp_dir().join(format!("stt-bundle-{}", std::process::id()));
    best_effort::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    for m in [
        "preprocessor.mlmodelc",
        "encoder.mlmodelc",
        "decoder.mlmodelc",
        "joint-decision.mlmodelc",
    ] {
        std::fs::create_dir_all(root.join(m)).unwrap();
    }
    // vocab is a directory instead of a file -> must fail
    std::fs::create_dir_all(root.join("parakeet_vocab.json")).unwrap();
    assert!(BundlePaths::resolve(&root).is_err());
    std::fs::remove_dir_all(root.join("parakeet_vocab.json")).unwrap();
    std::fs::write(root.join("parakeet_vocab.json"), b"{}").unwrap();
    assert!(BundlePaths::resolve(&root).is_ok());
    // replace encoder dir with regular file -> must fail
    std::fs::remove_dir_all(root.join("encoder.mlmodelc")).unwrap();
    std::fs::write(root.join("encoder.mlmodelc"), b"not-a-dir").unwrap();
    assert!(BundlePaths::resolve(&root).is_err());
    best_effort::remove_dir_all(&root);

    // 4. UTF-8 safe truncation never panics across random multibyte strings & byte budgets.
    let frags = ["a", "é", "日", "🦊", " ", "\u{2581}"];
    for _ in 0..512 {
        let mut s = String::new();
        for _ in 0..rng.range(0, 32) {
            s.push_str(frags[rng.range(0, frags.len())]);
        }
        let cap = rng.range(0, s.len().saturating_add(8));
        let cut = truncate_utf8(&s, cap);
        assert!(cut.len() <= cap);
        assert!(s.starts_with(cut));
    }
}

#[test]
fn formal_symlink_fifo_bidi_and_coreml_boundary_hardening() {
    use coreml_stt::load_report::snapshot_cache;
    use coreml_stt::{emits_to_token_spans, Emit};

    // 1. serve::parse_line rejects bidi controls in string request id.
    let bidi_id_line = json!({
        "id": "req\u{202e}1",
        "wav_path": "ok.wav",
        "sample_rate": SERVE_SAMPLE_RATE,
    })
    .to_string();
    assert!(parse_line(&bidi_id_line).is_err());

    // 2. emits_to_token_spans rejects non-finite offset_s and clamps non-finite/out-of-range probs.
    let vocab = Vocab::from_map(BTreeMap::from([("0".into(), " hi".into())])).unwrap();
    let emit = [Emit {
        token: 0,
        frame: 1,
        end_frame: 2,
        prob: f32::NAN,
    }];
    assert!(emits_to_token_spans(&emit, &vocab, f32::NAN).is_err());
    assert!(emits_to_token_spans(&emit, &vocab, f32::INFINITY).is_err());
    let spans = emits_to_token_spans(&emit, &vocab, 0.0).unwrap();
    assert_eq!(spans[0].prob, 0.0);

    // 3. BundlePaths::resolve rejects bidi chars in bundle_dir.
    assert!(BundlePaths::resolve(&std::env::temp_dir().join("bundle\u{202e}x")).is_err());

    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        let tmp = std::env::temp_dir().join(format!("coreml-stt-links-{}", std::process::id()));
        best_effort::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        // Vocab::load refuses symlinked vocab and FIFO without hanging.
        let real_vocab = tmp.join("real_vocab.json");
        std::fs::write(&real_vocab, r#"{"0":" a"}"#).unwrap();
        let sym_vocab = tmp.join("sym_vocab.json");
        symlink(&real_vocab, &sym_vocab).unwrap();
        assert!(Vocab::load(&sym_vocab).is_err());

        let fifo = tmp.join("vocab.fifo");
        let fifo_c = std::ffi::CString::new(fifo.to_str().unwrap()).unwrap();
        // SAFETY: mkfifo reads a NUL-terminated path that outlives the call.
        let made = unsafe { libc::mkfifo(fifo_c.as_ptr(), 0o600) };
        assert_eq!(made, 0);
        assert!(Vocab::load(&fifo).is_err());

        // BundlePaths::resolve refuses symlinked vocab or model directory.
        let bundle = tmp.join("bundle");
        std::fs::create_dir_all(&bundle).unwrap();
        for m in [
            "preprocessor.mlmodelc",
            "encoder.mlmodelc",
            "decoder.mlmodelc",
            "joint-decision.mlmodelc",
        ] {
            std::fs::create_dir_all(bundle.join(m)).unwrap();
        }
        symlink(&real_vocab, bundle.join("parakeet_vocab.json")).unwrap();
        let refused = BundlePaths::resolve(&bundle).unwrap_err().to_string();
        assert!(refused.contains("is a symlink"), "{refused}");
        std::fs::remove_file(bundle.join("parakeet_vocab.json")).unwrap();
        std::fs::write(bundle.join("parakeet_vocab.json"), r#"{"0":" a"}"#).unwrap();
        std::fs::remove_dir_all(bundle.join("encoder.mlmodelc")).unwrap();
        let outside_dir = tmp.join("outside_enc");
        std::fs::create_dir_all(&outside_dir).unwrap();
        symlink(&outside_dir, bundle.join("encoder.mlmodelc")).unwrap();
        let refused = BundlePaths::resolve(&bundle).unwrap_err().to_string();
        assert!(refused.contains("is a symlink"), "{refused}");

        // snapshot_cache refuses symlinked root and skips symlink cycles inside cache dir.
        let cache = tmp.join("cache");
        std::fs::create_dir_all(&cache).unwrap();
        std::fs::write(cache.join("entry.bin"), b"ok").unwrap();
        symlink(&cache, cache.join("loop")).unwrap();
        let sym_cache = tmp.join("sym_cache");
        symlink(&cache, &sym_cache).unwrap();
        assert_eq!(snapshot_cache(&sym_cache), None);
        let snap = snapshot_cache(&cache).expect("regular cache dir");
        assert_eq!(snap.entries, 1);

        best_effort::remove_dir_all(&tmp);
    }

    // 4. CoreML read_f32 / read_i32 enforce MLMultiArrayDataType match (no type confusion).
    #[cfg(target_os = "macos")]
    {
        let i32_arr = coreml_stt::coreml::new_i32(&[1, 2], &[1, 2]).unwrap();
        assert!(coreml_stt::coreml::read_f32(&i32_arr).is_err());
        let f32_arr = coreml_stt::coreml::new_f32(&[1, 2], &[1.0, 2.0]).unwrap();
        assert!(coreml_stt::coreml::read_i32(&f32_arr).is_err());
    }
}
