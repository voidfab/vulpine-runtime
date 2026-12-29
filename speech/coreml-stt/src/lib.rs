// Copyright (c) The Vulpine authors. Licensed under MIT OR Apache-2.0 (see the
// workspace `license` field).

//! Run Parakeet TDT 0.6B **v3** through Apple CoreML, encoder on the Neural
//! Engine, from the public FluidInference CoreML bundle.
//!
//! # Provenance
//!
//! The pipeline was reconstructed from:
//!
//! * the bundle's own `metadata.json` files and `model.mil` programs, which
//!   carry every tensor name, shape and dtype, the joint's 8193 + 5 logit
//!   split, and the decoder's `[8193, 640]` embedding;
//! * NVIDIA/NeMo's published configuration and description of TDT greedy
//!   decoding for `parakeet-tdt-0.6b-v3`;
//! * Apple's CoreML documentation for `MLModel`, `MLMultiArray`,
//!   `MLModelConfiguration.computeUnits` and `MLComputePlan`;
//! * reference transcripts of our own, used only to check parity.
//!
//! # Weights
//!
//! The models are **not** part of this crate. They come from
//! `FluidInference/parakeet-tdt-0.6b-v3-coreml` under **CC-BY-4.0**, derived
//! from **`nvidia/parakeet-tdt-0.6b-v3`** (CC-BY-4.0). Attribution to NVIDIA
//! is required by that licence wherever the weights are shipped or served.
//!
//! # Bundle layout
//!
//! `Recognizer::load` accepts either the bundle root (which contains a
//! `parakeet-v3/` directory) or the `parakeet-v3/` directory itself, and
//! expects inside it:
//!
//! ```text
//! preprocessor.mlmodelc     audio [1,240000] + length -> mel [1,128,1501] + mel_length
//! encoder.mlmodelc          mel + mel_length         -> encoder [1,1024,188] + encoder_length
//! decoder.mlmodelc          targets + h_in + c_in    -> decoder [1,640,1] + h_out + c_out
//! joint-decision.mlmodelc   encoder_step + decoder_step -> token_id + token_prob + duration
//! parakeet_vocab.json       {"<id>": "<piece>"} x 8192, no blank entry
//! ```

pub mod chunk;
pub mod decode;
pub mod load_report;
pub mod serve;
pub mod vocab;

#[cfg(target_os = "macos")]
pub mod coreml;

use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Result};
use fastrace::local::LocalSpan;
use serde::Serialize;

pub use decode::{
    tdt_greedy, tdt_greedy_with_boost, Emit, JointCandidates, TdtBoostStats, TdtConfig,
    TdtPhraseBooster, TdtSteps,
};
pub use load_report::{CacheUse, ModelLoad};
pub use vocab::{detokenise, Vocab};

pub mod commit;
pub use commit::{words_from_tokens, CommittedWord, TimedWord, WordCommitter};

#[cfg(test)]
mod spans_tests;

#[cfg(target_os = "macos")]
pub use coreml::{ComputeUnits, ModelPlacement};

/// One decoded sub-word piece and where it sits in the audio.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TokenSpan {
    /// Surface text of the piece, word-boundary marker already resolved to a
    /// space. Pieces concatenate to the transcript verbatim.
    pub text: String,
    pub start_s: f32,
    pub end_s: f32,
    /// The joint's softmax probability for the piece
    /// (`decode::Emit::prob`). Kept off the JSON so `transcribe --json` keeps
    /// its shape.
    #[serde(skip_serializing)]
    pub prob: f32,
}

/// A finished transcript.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Transcript {
    pub text: String,
    pub tokens: Vec<TokenSpan>,
}

/// The long-form passes.
///
/// Gap repair is ON by default: it is a no-op on
/// anything that fits in one encoder window (15 s), and on
/// long-form audio it recovers whole utterances the merge-only path drops
/// silently. Silence-aligned window starts stay OFF: on one minute of
/// audio they measured two wins and one regression.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TranscribeOptions {
    /// After the merge, re-decode ANY inter-token gap over `seam_gap_min_s`
    /// in a fresh window centred on it — where a seam that crosses it does
    /// not exist and the window is framed differently — and splice back
    /// what it finds. Default ON.
    pub seam_gap_repair: bool,
    /// Start each window after the first at the quietest frame near the
    /// nominal hop rather than at the hop itself. Default OFF.
    pub silence_aligned_windows: bool,
    /// Gap length that makes a hole a repair candidate.
    pub seam_gap_min_s: f32,
    /// Re-decode a window that decodes to zero tokens although it carries
    /// speech as two halves, recursively
    /// ([`chunk::decode_with_zero_token_retry`]). Default OFF.
    pub zero_token_retry: bool,
}

impl Default for TranscribeOptions {
    fn default() -> Self {
        Self {
            seam_gap_repair: true,
            silence_aligned_windows: false,
            seam_gap_min_s: chunk::SEAM_GAP_MIN_S,
            zero_token_retry: false,
        }
    }
}

impl TranscribeOptions {
    /// The merge-only long-form path: no repair, no silence alignment;
    /// kept so a caller can ask for it as a
    /// named baseline.
    pub fn merge_only() -> Self {
        Self {
            seam_gap_repair: false,
            ..Self::default()
        }
    }
}

/// What one gap's repair decode did — the per-gap row behind the counters,
/// so a report can show which gap was at a seam and what it recovered
/// rather than only how many there were.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GapOutcome {
    pub start_s: f32,
    pub end_s: f32,
    /// Whether the gap overlaps a window seam region. A label.
    pub at_seam: bool,
    /// `hole_repaired`, `merge_dropped`, `silence_confirmed`, `edge_only`
    /// or `punctuation_only`.
    pub class: &'static str,
    pub tokens_spliced: usize,
    /// What was spliced back in, detokenised. Empty unless something was.
    pub text: String,
}

/// What the long-form passes did on one clip.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct LongFormReport {
    /// Windows the clip was cut into.
    pub windows: usize,
    /// Windows a fixed hop would have produced (differs only if a moved
    /// start changed how much audio was left for the tail).
    pub windows_nominal: usize,
    /// Windows whose start a silence search moved off the nominal hop.
    pub windows_moved: usize,
    /// Signed shift of each window's start against the nominal hop, in ms.
    pub window_shift_ms: Vec<i64>,
    /// Largest absolute shift, in ms.
    pub max_abs_shift_ms: i64,
    /// Inter-token gaps over the threshold, wherever they sit.
    pub gaps_found: usize,
    /// How many of those overlap a window seam region. A label: the repair
    /// covers every gap, and the one real hole measured sat inside a
    /// single window.
    pub gaps_at_seam: usize,
    /// Gaps where the fresh window decoded words neither original window
    /// produced: a real hole, now filled.
    pub holes_repaired: usize,
    /// Gaps where the fresh window also decoded nothing: genuine silence.
    pub silences_confirmed: usize,
    /// Gaps where the fresh window only re-decoded words the original
    /// windows had already produced and the merge then dropped: a hole, but
    /// the merge lost them rather than the decoder.
    pub gaps_merge_dropped: usize,
    /// Gaps whose fresh tokens were all edge copies of the neighbouring
    /// words; nothing to splice.
    pub gaps_edge_only: usize,
    /// Gaps whose fresh tokens carried no alphanumeric character at all —
    /// punctuation only, refused (a `..` splice).
    pub gaps_punctuation_only: usize,
    /// Tokens spliced back in across every gap.
    pub tokens_spliced: usize,
    /// Extra encoder windows the repair pass ran.
    pub repair_decodes: usize,
    /// Wall time the repair decodes cost, in ms.
    pub repair_ms: f64,
    /// Windows the zero-token retry split because they decoded to nothing
    /// over speech.
    pub zero_token_windows: usize,
    /// Extra half-window decodes the zero-token retry ran.
    pub zero_token_retry_decodes: usize,
    /// One row per gap, in transcript order.
    pub gaps: Vec<GapOutcome>,
}

/// Where CoreML says it will run each model.
#[derive(Debug, Clone, Serialize)]
pub struct PlacementReport {
    pub compute_units: String,
    #[cfg(target_os = "macos")]
    pub models: Vec<ModelPlacement>,
}

/// Seconds of audio per encoder frame.
///
/// The preprocessor uses a 10 ms hop (160 samples at 16 kHz) and the encoder
/// subsamples by 8, so one encoder frame is 80 ms. That also reconciles the
/// declared shapes: 1501 mel frames in, 188 encoder frames out.
pub const FRAME_S: f32 = 0.08;

/// Files the bundle must provide.
#[derive(Debug, Clone)]
pub struct BundlePaths {
    pub root: PathBuf,
    pub preprocessor: PathBuf,
    pub encoder: PathBuf,
    pub decoder: PathBuf,
    pub joint: PathBuf,
    pub vocab: PathBuf,
}

impl BundlePaths {
    /// Reject path traversal, separators, control/bidi chars, overlong names, or NUL in `VULPINE_COREML_STT_ENCODER`.
    pub fn validate_encoder_name(name: &str) -> Result<()> {
        if name.is_empty()
            || name.len() > 255
            || name == "."
            || name == ".."
            || name.contains(['/', '\\', '\0'])
            || name.chars().any(|c| {
                c.is_control()
                    || matches!(
                        c,
                        '\u{061C}'
                            | '\u{200E}'
                            | '\u{200F}'
                            | '\u{2028}'..='\u{202E}'
                            | '\u{2066}'..='\u{2069}'
                    )
            })
        {
            bail!("VULPINE_COREML_STT_ENCODER must be a plain filename under the bundle root");
        }
        Ok(())
    }

    /// Resolve either the bundle root or the `parakeet-v3` directory.
    pub fn resolve(bundle_dir: &Path) -> Result<Self> {
        if bundle_dir.to_string_lossy().chars().any(|c| {
            c.is_control()
                || matches!(
                    c,
                    '\u{061C}'
                        | '\u{200E}'
                        | '\u{200F}'
                        | '\u{2028}'..='\u{202E}'
                        | '\u{2066}'..='\u{2069}'
                )
        }) {
            bail!("bundle directory path contains control or bidi characters");
        }
        let nested = bundle_dir.join("parakeet-v3");
        let root = if std::fs::symlink_metadata(&nested).is_ok_and(|m| m.file_type().is_dir()) {
            nested
        } else {
            bundle_dir.to_path_buf()
        };
        // A bench-only escape hatch so an encoder quantisation can be swapped
        // without a rebuild; unset means the primary int8 encoder.
        let encoder_name = std::env::var("VULPINE_COREML_STT_ENCODER")
            .unwrap_or_else(|_| "encoder.mlmodelc".to_string());
        Self::validate_encoder_name(&encoder_name)?;
        let p = Self {
            preprocessor: root.join("preprocessor.mlmodelc"),
            encoder: root.join(&encoder_name),
            decoder: root.join("decoder.mlmodelc"),
            joint: root.join("joint-decision.mlmodelc"),
            vocab: root.join("parakeet_vocab.json"),
            root,
        };
        for (path, is_dir) in [
            (&p.preprocessor, true),
            (&p.encoder, true),
            (&p.decoder, true),
            (&p.joint, true),
            (&p.vocab, false),
        ] {
            let what = if is_dir { "directory" } else { "regular file" };
            let why = match std::fs::symlink_metadata(path).map(|m| m.file_type()) {
                Ok(kind) if kind.is_symlink() => {
                    "is a symlink (a Hugging Face cache holds symlinks; copy the files)".to_string()
                }
                Ok(kind) if (is_dir && kind.is_dir()) || (!is_dir && kind.is_file()) => continue,
                Ok(_) => format!("is not a {what}"),
                Err(error) => format!("cannot be read: {error}"),
            };
            bail!(
                "bundle is incomplete: {} {why} (looked under {})",
                path.display(),
                p.root.display()
            );
        }
        Ok(p)
    }
}

/// Convert TDT greedy emissions into timed sub-word spans offset by `offset_s`.
pub fn emits_to_token_spans(
    emits: &[Emit],
    vocab: &Vocab,
    offset_s: f32,
) -> Result<Vec<TokenSpan>> {
    if !offset_s.is_finite() {
        bail!("offset_s must be finite");
    }
    let mut spans = Vec::with_capacity(emits.len());
    for e in emits {
        let piece = vocab
            .piece(e.token)
            .ok_or_else(|| anyhow!("token {} is outside the vocabulary", e.token))?;
        let prob = if e.prob.is_finite() {
            e.prob.clamp(0.0, 1.0)
        } else {
            0.0
        };
        spans.push(TokenSpan {
            text: vocab::detokenise_piece(piece),
            start_s: offset_s + e.frame as f32 * FRAME_S,
            end_s: offset_s + e.end_frame as f32 * FRAME_S,
            prob,
        });
    }
    Ok(spans)
}

/// Shared offline long-form transcription pipeline used by [`Recognizer::transcribe_long_form`]
/// and deterministic offline parity gates (window planning, aligned merge, optional gap repair,
/// and SentencePiece detokenisation).
pub fn transcribe_long_form_with<F>(
    pcm16k: &[f32],
    opts: &TranscribeOptions,
    mut decode_window: F,
) -> Result<(Transcript, LongFormReport)>
where
    F: FnMut(&[f32], f32) -> Result<Vec<TokenSpan>>,
{
    let nominal = chunk::plan_windows(pcm16k.len(), chunk::WINDOW_SAMPLES, chunk::OVERLAP_SAMPLES);
    let windows = if opts.silence_aligned_windows {
        chunk::plan_windows_silence_aligned(pcm16k, chunk::WINDOW_SAMPLES, chunk::OVERLAP_SAMPLES)
    } else {
        nominal.clone()
    };
    let mut report = LongFormReport {
        windows: windows.len(),
        windows_nominal: nominal.len(),
        ..Default::default()
    };
    // Audio longer than one window gets a `coreml_stt.long_form` span over its windows (and
    // any seam-gap repair windows); one window is its own span.
    let _long_form = (windows.len() > 1).then(|| {
        LocalSpan::enter_with_local_parent("coreml_stt.long_form")
            .with_property(|| ("windows", windows.len().to_string()))
    });
    if opts.silence_aligned_windows {
        for (w, n) in windows.iter().zip(nominal.iter()) {
            let delta = (w.start_sample as i128 - n.start_sample as i128).saturating_mul(1000)
                / chunk::SAMPLE_RATE as i128;
            let shift_ms = delta.clamp(i64::MIN as i128, i64::MAX as i128) as i64;
            if shift_ms != 0 {
                report.windows_moved += 1;
            }
            report.max_abs_shift_ms = report.max_abs_shift_ms.max(shift_ms.saturating_abs());
            report.window_shift_ms.push(shift_ms);
        }
    }

    let mut tokens: Vec<TokenSpan> = Vec::new();
    let mut raw: Vec<TokenSpan> = Vec::new();
    for (i, w) in windows.iter().enumerate() {
        let slice = &pcm16k[w.start_sample..w.start_sample + w.len];
        let spans = if opts.zero_token_retry {
            let (spans, extra) =
                chunk::decode_with_zero_token_retry(slice, w.start_s(), &mut decode_window)?;
            if extra > 0 {
                report.zero_token_windows += 1;
                report.zero_token_retry_decodes += extra;
            }
            spans
        } else {
            decode_window(slice, w.start_s())?
        };
        raw.extend(spans.iter().cloned());
        if i == 0 {
            tokens = spans;
        } else {
            let overlap = chunk::actual_overlap(&windows[i - 1], w);
            chunk::merge_aligned(&mut tokens, spans, w, overlap);
        }
    }

    if opts.seam_gap_repair && windows.len() > 1 {
        repair_gaps_with(
            pcm16k,
            &windows,
            &raw,
            &mut tokens,
            opts,
            &mut report,
            &mut decode_window,
        )?;
    }

    let text = detokenise(tokens.iter().map(|t| t.text.as_str()));
    Ok((Transcript { text, tokens }, report))
}

fn repair_gaps_with<F>(
    pcm16k: &[f32],
    windows: &[chunk::Window],
    raw: &[TokenSpan],
    tokens: &mut Vec<TokenSpan>,
    opts: &TranscribeOptions,
    report: &mut LongFormReport,
    decode_window: &mut F,
) -> Result<()>
where
    F: FnMut(&[f32], f32) -> Result<Vec<TokenSpan>>,
{
    let gaps = chunk::find_gaps(tokens, windows, opts.seam_gap_min_s);
    report.gaps_found = gaps.len();
    report.gaps_at_seam = gaps.iter().filter(|g| g.at_seam).count();
    for gap in gaps.iter().rev() {
        let before = word_before(tokens, gap.at);
        let after = word_after(tokens, gap.at);
        let w = chunk::repair_window(gap, pcm16k.len(), chunk::WINDOW_SAMPLES);
        let slice = &pcm16k[w.start_sample..w.start_sample + w.len];
        let t0 = std::time::Instant::now();
        let fresh = decode_window(slice, w.start_s())?;
        report.repair_ms += t0.elapsed().as_secs_f64() * 1000.0;
        report.repair_decodes += 1;
        let inside = chunk::tokens_in_gap(&fresh, gap, &before, &after);
        let mut row = GapOutcome {
            start_s: gap.start_s,
            end_s: gap.end_s,
            at_seam: gap.at_seam,
            class: "edge_only",
            tokens_spliced: 0,
            text: String::new(),
        };
        if inside.is_empty() {
            if fresh.is_empty() {
                report.silences_confirmed += 1;
                row.class = "silence_confirmed";
            } else {
                report.gaps_edge_only += 1;
            }
            report.gaps.push(row);
            continue;
        }
        if !chunk::has_content(&inside) {
            report.gaps_punctuation_only += 1;
            row.class = "punctuation_only";
            row.text = detokenise(inside.iter().map(|t| t.text.as_str()));
            report.gaps.push(row);
            continue;
        }
        let novel = inside.iter().any(|t| !decoded_already(raw, t));
        let spliced = chunk::splice_gap(tokens, gap, &inside);
        report.tokens_spliced += spliced;
        row.tokens_spliced = spliced;
        row.text = detokenise(inside.iter().map(|t| t.text.as_str()));
        if novel {
            report.holes_repaired += 1;
            row.class = "hole_repaired";
        } else {
            report.gaps_merge_dropped += 1;
            row.class = "merge_dropped";
        }
        report.gaps.push(row);
    }
    report.gaps.reverse();
    Ok(())
}

fn decoded_already(raw: &[TokenSpan], t: &TokenSpan) -> bool {
    raw.iter()
        .any(|r| r.text == t.text && (r.start_s - t.start_s).abs() <= 0.5)
}

fn word_before(tokens: &[TokenSpan], at: usize) -> String {
    if at == 0 || at > tokens.len() {
        return String::new();
    }
    let mut start = at - 1;
    while start > 0 && !tokens[start].text.starts_with(' ') {
        start -= 1;
    }
    tokens[start..at].iter().map(|t| t.text.as_str()).collect()
}

fn word_after(tokens: &[TokenSpan], at: usize) -> String {
    if at >= tokens.len() {
        return String::new();
    }
    let mut end = at + 1;
    while end < tokens.len() && !tokens[end].text.starts_with(' ') {
        end += 1;
    }
    tokens[at..end].iter().map(|t| t.text.as_str()).collect()
}

#[cfg(target_os = "macos")]
mod runner {
    use super::*;
    use crate::coreml::{self, Model};
    use objc2::rc::Retained;
    use objc2_core_ml::MLMultiArray;

    /// Fixed encoder window, in samples.
    const WINDOW: usize = chunk::WINDOW_SAMPLES;
    /// Mel frames the encoder expects.
    const MEL_FRAMES: usize = 1501;
    const MEL_BINS: usize = 128;
    const ENC_DIM: usize = 1024;
    const ENC_FRAMES: usize = 188;
    const DEC_DIM: usize = 640;
    const LSTM_LAYERS: usize = 2;
    /// Silence the warm pass feeds: 0.5 s.
    const WARM_SAMPLES: usize = 8_000;

    /// A loaded recogniser: four CoreML models plus the vocabulary.
    pub struct Recognizer {
        paths: BundlePaths,
        units: ComputeUnits,
        preprocessor: Model,
        encoder: Model,
        decoder: Model,
        joint: Model,
        vocab: Vocab,
        cfg: TdtConfig,
        /// Token id fed to the prediction network as start-of-sequence.
        sos: u32,
        /// The `[1, 240000]` audio input, reused across
        /// windows; `None` until the first window.
        audio_in: Option<Retained<MLMultiArray>>,
        /// Leading samples of `audio_in` that may be non-zero (the last
        /// window's length); everything past it is zero.
        audio_dirty: usize,
        /// Reuse `audio_in` (default). `VULPINE_COREML_STT_FRESH_INPUT=1`
        /// allocates a fresh array per window instead: a switch for benches.
        reuse_input: bool,
        /// How long each model's load took and whether the compiled-model cache served it.
        load_report: Vec<ModelLoad>,
        /// Optional decode-time phrase booster; `None` restores unboosted decode.
        phrase_booster: Option<Box<dyn TdtPhraseBooster>>,
        /// Boost summary from the most recent `transcribe` / `transcribe_long_form` call.
        last_boost_stats: TdtBoostStats,
    }

    impl Recognizer {
        /// Each model's load, in load order.
        pub fn load_report(&self) -> &[ModelLoad] {
            &self.load_report
        }

        /// Load every model in the bundle. The first ever load of the encoder
        /// on a machine pays a full Neural Engine compile (tens of seconds);
        /// CoreML's on-disk compile cache makes later loads about a second.
        pub fn load(bundle_dir: &Path, compute_units: ComputeUnits) -> Result<Self> {
            let paths = BundlePaths::resolve(bundle_dir)?;
            let vocab = Vocab::load(&paths.vocab)?;
            let blank_id = vocab.blank_id();
            // NeMo's prediction network takes an all-zero embedding for
            // start-of-sequence; the export has no separate zero path, so the
            // blank row of the `[8193, 640]` embedding stands in for it. The
            // env var exists only so the choice can be A/B-checked against
            // the reference transcripts.
            let sos = match std::env::var("VULPINE_COREML_STT_SOS") {
                Ok(v) => {
                    let parsed = v.parse::<u32>().map_err(|_not_a_number| {
                        anyhow!("VULPINE_COREML_STT_SOS must be an integer")
                    })?;
                    if parsed > blank_id {
                        bail!("VULPINE_COREML_STT_SOS ({parsed}) exceeds blank_id ({blank_id})");
                    }
                    parsed
                }
                Err(_) => blank_id,
            };
            // Each model's load, timed and bracketed by a read of CoreML's compiled-model cache.
            let cache = load_report::cache_root();
            let mut loads = Vec::with_capacity(4);
            let mut load_one = |model: &'static str, path: &Path| -> Result<Model> {
                let (loaded, report) = load_report::timed(model, cache.as_deref(), || {
                    Model::load(path, compute_units)
                });
                loads.push(report);
                loaded
            };
            let preprocessor = load_one("preprocessor", &paths.preprocessor)?;
            let encoder = load_one("encoder", &paths.encoder)?;
            let decoder = load_one("decoder", &paths.decoder)?;
            let joint = load_one("joint", &paths.joint)?;
            Ok(Self {
                preprocessor,
                encoder,
                decoder,
                joint,
                load_report: loads,
                cfg: TdtConfig {
                    blank_id,
                    max_symbols_per_frame: 10,
                },
                vocab,
                paths,
                units: compute_units,
                sos,
                audio_in: None,
                audio_dirty: 0,
                reuse_input: std::env::var("VULPINE_COREML_STT_FRESH_INPUT").as_deref() != Ok("1"),
                phrase_booster: None,
                last_boost_stats: TdtBoostStats::default(),
            })
        }

        pub fn bundle(&self) -> &BundlePaths {
            &self.paths
        }

        pub fn vocab(&self) -> &Vocab {
            &self.vocab
        }

        pub fn blank_id(&self) -> u32 {
            self.cfg.blank_id
        }

        /// Attach or clear a decode-time phrase booster (`None` disables boosting).
        pub fn set_phrase_booster(&mut self, booster: Option<Box<dyn TdtPhraseBooster>>) {
            self.phrase_booster = booster;
            self.last_boost_stats = TdtBoostStats::default();
        }

        /// Phrase-boost summary from the most recent decode.
        pub fn last_boost_stats(&self) -> TdtBoostStats {
            self.last_boost_stats
        }

        /// Run one throwaway window of 0.5 s of silence through the whole pipeline
        /// so the Neural Engine is awake before the first real window
        /// after an idle stretch. The output is discarded; the recogniser
        /// carries no state between windows, so nothing leaks into the
        /// next transcript.
        pub fn warm(&mut self) -> Result<()> {
            let saved = self.last_boost_stats;
            let res = self.transcribe_window(&[0f32; WARM_SAMPLES], 0.0);
            self.last_boost_stats = saved;
            res?;
            Ok(())
        }

        /// Transcribe 16 kHz mono PCM in `[-1, 1]`.
        pub fn transcribe(&mut self, pcm16k: &[f32]) -> Result<Transcript> {
            let (tr, _) = self.transcribe_long_form(pcm16k, &TranscribeOptions::default())?;
            Ok(tr)
        }

        /// Transcribe with the optional long-form passes, and report what
        /// they did. `TranscribeOptions::default()` is exactly
        /// [`Recognizer::transcribe`].
        pub fn transcribe_long_form(
            &mut self,
            pcm16k: &[f32],
            opts: &TranscribeOptions,
        ) -> Result<(Transcript, LongFormReport)> {
            self.last_boost_stats = TdtBoostStats::default();
            transcribe_long_form_with(pcm16k, opts, |slice, offset_s| {
                self.transcribe_window(slice, offset_s)
            })
        }

        /// One 15 s window: preprocess, encode, TDT-decode. A `coreml_stt.window` span (property
        /// `samples`) with `coreml_stt.preprocess`, `coreml_stt.encode` and `coreml_stt.tdt_decode` under it,
        /// nested under the caller's local span.
        fn transcribe_window(&mut self, pcm: &[f32], offset_s: f32) -> Result<Vec<TokenSpan>> {
            // Every CoreML call autoreleases its outputs. A plain worker thread has
            // no pool of its own, so without this one they stay until the thread ends: about 3 MB a window, and
            // after about 130 sessions CoreML threw an exception Rust cannot catch (the process aborted). Drained per window.
            objc2::rc::autoreleasepool(|_| self.transcribe_window_pooled(pcm, offset_s))
        }

        fn transcribe_window_pooled(
            &mut self,
            pcm: &[f32],
            offset_s: f32,
        ) -> Result<Vec<TokenSpan>> {
            let _window = LocalSpan::enter_with_local_parent("coreml_stt.window")
                .with_property(|| ("samples", pcm.len().to_string()));
            if pcm.len() > WINDOW {
                bail!(
                    "window of {} samples exceeds the encoder's {WINDOW}",
                    pcm.len()
                );
            }
            if pcm.iter().any(|s| !s.is_finite()) {
                bail!("window audio contains non-finite samples");
            }
            // The graph's audio input is a fixed [1, 240000]; shorter audio is
            // zero-padded and its true length passed alongside, which is what
            // the exported `audio_length` input is for.
            //
            // One input array is
            // kept for the recogniser's life and overwritten in place —
            // the new audio at the front, and only the part the previous,
            // longer window dirtied re-zeroed — instead of a fresh 240 000
            // float Vec, a fresh MLMultiArray and a full strided fill per
            // window.
            if !self.reuse_input {
                self.audio_in = None;
            }
            let audio = match self.audio_in.take() {
                Some(arr) => arr,
                None => {
                    self.audio_dirty = 0;
                    coreml::new_f32(&[1, WINDOW], &vec![0f32; WINDOW])?
                }
            };
            let written = coreml::write_row_prefix_f32(&audio, pcm, self.audio_dirty);
            // A failed write leaves the array in an unknown state: drop it
            // so the next window allocates a clean one.
            written?;
            self.audio_dirty = pcm.len();
            let audio = self.audio_in.insert(audio).clone();
            let audio_len = coreml::new_i32(&[1], &[pcm.len() as i32])?;
            let pre = {
                let _span = LocalSpan::enter_with_local_parent("coreml_stt.preprocess");
                self.preprocessor
                    .predict(&[("audio_signal", &audio), ("audio_length", &audio_len)])?
            };
            let mel = pre.array("mel")?;
            let mel_len = pre.array("mel_length")?;
            // Assert the front end really produced the encoder's input shape.
            // A silent mismatch here would be a whole-corpus accuracy bug, not
            // a crash, so it is worth one cheap check per window.
            let mel_count = coreml::count(&mel);
            if mel_count != MEL_BINS * MEL_FRAMES {
                bail!(
                    "preprocessor produced {mel_count} mel values, expected {} ({MEL_BINS} x {MEL_FRAMES})",
                    MEL_BINS * MEL_FRAMES
                );
            }

            let enc_out = {
                let _span = LocalSpan::enter_with_local_parent("coreml_stt.encode");
                self.encoder
                    .predict(&[("mel", &mel), ("mel_length", &mel_len)])?
            };
            let enc_arr = enc_out.array("encoder")?;
            let enc_len_arr = enc_out.array("encoder_length")?;
            let enc = coreml::read_f32(&enc_arr)?;
            let enc_len = coreml::read_i32(&enc_len_arr)?;
            if enc.len() != ENC_DIM * ENC_FRAMES {
                bail!(
                    "encoder returned {} floats, expected {}",
                    enc.len(),
                    ENC_DIM * ENC_FRAMES
                );
            }
            let n_frames = ((*enc_len.first().unwrap_or(&0)).max(0) as usize).min(ENC_FRAMES);

            let mut backend = CoreMlTdt {
                enc: &enc,
                n_frames,
                decoder: &self.decoder,
                joint: &self.joint,
                h: vec![0f32; LSTM_LAYERS * DEC_DIM],
                c: vec![0f32; LSTM_LAYERS * DEC_DIM],
                dec_out: vec![0f32; DEC_DIM],
                sos: self.sos,
            };
            let (emits, boost_stats) =
                tdt_greedy_with_boost(&mut backend, &self.cfg, self.phrase_booster.as_deref_mut())?;
            self.last_boost_stats.boosted_frames = self
                .last_boost_stats
                .boosted_frames
                .saturating_add(boost_stats.boosted_frames);
            if boost_stats.net_score.is_finite() {
                self.last_boost_stats.net_score += boost_stats.net_score;
            }
            emits_to_token_spans(&emits, &self.vocab, offset_s)
        }

        /// Ask CoreML where each op of each model would run.
        pub fn placement_report(&self) -> Result<PlacementReport> {
            let mut models = Vec::new();
            for p in [
                &self.paths.preprocessor,
                &self.paths.encoder,
                &self.paths.decoder,
                &self.paths.joint,
            ] {
                models.push(coreml::placement(p, self.units)?);
            }
            Ok(PlacementReport {
                compute_units: self.units.as_str().to_string(),
                models,
            })
        }
    }

    /// Binds the greedy loop to the two small CoreML models.
    struct CoreMlTdt<'a> {
        enc: &'a [f32],
        n_frames: usize,
        decoder: &'a Model,
        joint: &'a Model,
        h: Vec<f32>,
        c: Vec<f32>,
        dec_out: Vec<f32>,
        sos: u32,
    }

    impl CoreMlTdt<'_> {
        fn run_decoder(&mut self, token: u32) -> Result<()> {
            let token_i32 = i32::try_from(token)
                .map_err(|_too_large| anyhow!("decoder token {token} overflows i32"))?;
            let targets = coreml::new_i32(&[1, 1], &[token_i32])?;
            // `target_length` is an input of the exported graph but its only
            // consumer is an identity op, so the value is inert; 1 is the
            // truthful description of what we pass.
            let target_len = coreml::new_i32(&[1], &[1])?;
            let h_in = coreml::new_f32(&[LSTM_LAYERS, 1, DEC_DIM], &self.h)?;
            let c_in = coreml::new_f32(&[LSTM_LAYERS, 1, DEC_DIM], &self.c)?;
            let out = self.decoder.predict(&[
                ("targets", &targets),
                ("target_length", &target_len),
                ("h_in", &h_in),
                ("c_in", &c_in),
            ])?;
            let dec = out.array("decoder")?;
            let h = out.array("h_out")?;
            let c = out.array("c_out")?;
            let dec_out = coreml::read_f32(&dec)?;
            let h_out = coreml::read_f32(&h)?;
            let c_out = coreml::read_f32(&c)?;
            if dec_out.len() != DEC_DIM
                || h_out.len() != LSTM_LAYERS * DEC_DIM
                || c_out.len() != LSTM_LAYERS * DEC_DIM
            {
                bail!(
                    "decoder output shape mismatch: dec={}, h={}, c={}",
                    dec_out.len(),
                    h_out.len(),
                    c_out.len()
                );
            }
            self.dec_out = dec_out;
            self.h = h_out;
            self.c = c_out;
            Ok(())
        }

        /// Gather encoder frame `t` out of the `[1, 1024, 188]` output.
        fn encoder_step(&self, t: usize) -> Result<Retained<MLMultiArray>> {
            if t >= ENC_FRAMES || self.enc.len() < ENC_DIM * ENC_FRAMES {
                bail!(
                    "encoder frame index {t} out of bounds (frames={ENC_FRAMES}, enc_len={})",
                    self.enc.len()
                );
            }
            let mut step = vec![0f32; ENC_DIM];
            for (ch, dst) in step.iter_mut().enumerate() {
                *dst = self.enc[ch * ENC_FRAMES + t];
            }
            coreml::new_f32(&[1, ENC_DIM, 1], &step)
        }
    }

    impl TdtSteps for CoreMlTdt<'_> {
        fn n_frames(&self) -> usize {
            self.n_frames
        }

        fn reset(&mut self) -> Result<()> {
            self.h.iter_mut().for_each(|x| *x = 0.0);
            self.c.iter_mut().for_each(|x| *x = 0.0);
            let sos = self.sos;
            self.run_decoder(sos)
        }

        fn predict(&mut self, token: u32) -> Result<()> {
            self.run_decoder(token)
        }

        fn joint(&mut self, t: usize) -> Result<(u32, u32, f32)> {
            let enc_step = self.encoder_step(t)?;
            let dec_step = coreml::new_f32(&[1, DEC_DIM, 1], &self.dec_out)?;
            let out = self
                .joint
                .predict(&[("encoder_step", &enc_step), ("decoder_step", &dec_step)])?;
            let token_arr = out.array("token_id")?;
            let dur_arr = out.array("duration")?;
            let prob_arr = out.array("token_prob")?;
            let token = *coreml::read_i32(&token_arr)?
                .first()
                .ok_or_else(|| anyhow!("joint returned an empty token_id"))?;
            let duration = *coreml::read_i32(&dur_arr)?
                .first()
                .ok_or_else(|| anyhow!("joint returned an empty duration"))?;
            let raw_prob = *coreml::read_f32(&prob_arr)?.first().unwrap_or(&0.0);
            let prob = if raw_prob.is_finite() {
                raw_prob.clamp(0.0, 1.0)
            } else {
                0.0
            };
            if token < 0 || duration < 0 {
                bail!("joint returned a negative token/duration ({token}, {duration})");
            }
            Ok((token as u32, duration as u32, prob))
        }
    }
}

#[cfg(target_os = "macos")]
pub use runner::Recognizer;
