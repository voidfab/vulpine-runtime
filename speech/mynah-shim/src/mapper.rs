//! The frame mapper between the STT worker wire and a mynah-asr v2 stream; no I/O.
//!
//! The gateway side is the STT worker wire (the `stt_shim_wire` crate):
//! binary frames of f32le mono PCM at 24 kHz in, `setlanguage`, `getstatus` and `stop` text in; `status` speech start
//! and end, `interim`, `final` and `error` out, every speech event under a numeric `utteranceId`. The server side is
//! mynah-asr's `GET /v1/audio/stream`, protocol v2 (mynah-asr's `server.md` and `server/sched.c`): binary
//! f32le at 16 kHz (`format=f32le`; it refuses any other rate) and `finalize` and `reset` out; `delta`, `eou`, `done`
//! and `error` in.
//!
//! The rules that follow from mynah's source:
//!
//! - mynah sends no speech start, so the first delta of an utterance opens it with one synthesized (late by mynah's
//!   first-partial wait);
//! - a Nemotron delta is final and carries only the new text (greedy RNNT never retracts), so `interim` carries the
//!   running text;
//! - an `eou` is speech end, and the shim asks mynah to `finalize`: the endpoint can come before the last words, and the
//!   tail mynah flushes before `done` joins the final. mynah's server attaches no VAD as shipped, so no `eou` comes;
//!   until one does, audio with no new text for [`MapperConfig::text_gap_ms`] ends the utterance the same way;
//! - after `done` (and after `reset`) mynah's stream starts again at audio time 0, so the first delta of a fresh stream
//!   has `t0` 0. A `stop` is `reset`, and until a fresh delta arrives the old stream's late deltas (`t0` above 0), its
//!   `eou` and its `done` are dropped;
//! - the gateway's optional `flush` ends an open utterance as an `eou` would, and the shim
//!   answers `flushed` after the final mynah's `done` joins (at once when nothing is open), so a push-to-talk release
//!   does not wait out the gateway's 2.5 s fallback; a `stop` cancels the answer.

use serde_json::Value;
use stt_shim_wire::{
    carrier::{CarrierOut, ShimMapper},
    resample::{Resampler24kTo16k, OUTPUT_RATE_HZ},
    wire,
};

/// Audio with no new text, in ms, that ends an open utterance when mynah sends no `eou`: two and a half of
/// Nemotron's 320 ms chunks at the default lookahead. Not tuned yet.
pub const DEFAULT_TEXT_GAP_MS: u32 = 800;

/// What the shim answers to `getstatus`: no speech words, so the gateway reads no VAD event.
pub const READY: &str = "mynah stream ready";

/// An upstream error's words, at most this many characters, on one line.
const ERROR_CHARS: usize = 200;

/// Bound accumulated utterance text so a runaway upstream cannot exhaust memory.
const MAX_UTTERANCE_BYTES: usize = 256 * 1024;

/// One message the mapper asks its carrier to send.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Out {
    /// A binary frame for mynah: f32le mono samples at 16 kHz.
    UpstreamAudio(Vec<u8>),
    /// A JSON control text for mynah (`finalize`, `reset`).
    UpstreamText(String),
    /// A JSON text for the gateway, on the STT worker wire.
    Worker(String),
}

/// How the mapper ends an utterance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MapperConfig {
    /// Audio sent with no new text, in ms, that ends an open utterance as an `eou` would; 0 waits for `eou` (or
    /// mynah's own `done`) only.
    pub text_gap_ms: u32,
    /// Audio sent since an utterance opened, in ms, that ends it as an `eou` would, so sound that never pauses (a
    /// television) still gets its finals; what follows opens the next utterance. 0 sets no limit.
    pub max_utterance_ms: u32,
}

impl Default for MapperConfig {
    fn default() -> Self {
        Self {
            text_gap_ms: DEFAULT_TEXT_GAP_MS,
            max_utterance_ms: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// Speech start sent; speech end not yet.
    Open,
    /// Speech end and `finalize` sent; mynah's `done` not yet.
    Finalizing,
}

#[derive(Debug, Clone)]
struct Utterance {
    utterance_id: u32,
    phase: Phase,
    /// The deltas so far, joined as they came.
    text: String,
}

/// The state of one worker connection bridged to one mynah stream.
#[derive(Debug, Clone)]
pub struct Mapper {
    resampler: Resampler24kTo16k,
    /// The text gap in 16 kHz samples, or `None` to wait for `eou`.
    text_gap: Option<u64>,
    /// The longest utterance in 16 kHz samples, or `None` for no limit.
    max_utterance: Option<u64>,
    next_utterance_id: u32,
    utterance: Option<Utterance>,
    /// 16 kHz samples sent since the open utterance's last delta.
    since_text: u64,
    /// 16 kHz samples sent since the open utterance opened.
    since_open: u64,
    /// A `reset` was sent and no delta of the fresh stream has come yet.
    stale: bool,
    /// The gateway sent `flush` while an utterance was open: `flushed` goes out after mynah's `done` settles it.
    flush_pending: bool,
    /// The resampler's output for the frame in hand.
    resampled: Vec<f32>,
}

impl Default for Mapper {
    fn default() -> Self {
        Self::new(MapperConfig::default())
    }
}

impl Mapper {
    /// A mapper for one connection.
    #[must_use]
    pub fn new(config: MapperConfig) -> Self {
        let samples = |ms: u32| {
            (ms > 0).then(|| u64::from(ms).saturating_mul(u64::from(OUTPUT_RATE_HZ)) / 1_000)
        };
        Self {
            resampler: Resampler24kTo16k::new(),
            text_gap: samples(config.text_gap_ms),
            max_utterance: samples(config.max_utterance_ms),
            next_utterance_id: 1,
            utterance: None,
            since_text: 0,
            since_open: 0,
            stale: false,
            flush_pending: false,
            resampled: Vec::new(),
        }
    }

    /// A binary frame from the gateway: f32le samples at 24 kHz become one f32le frame at 16 kHz, and the audio counts
    /// toward the text gap of an open utterance.
    #[must_use]
    pub fn on_worker_audio(&mut self, f32le: &[u8]) -> Vec<Out> {
        if f32le.len() > wire::MAX_AUDIO_FRAME_BYTES {
            return vec![Out::Worker(wire::error(
                "audio frame exceeds size limit",
                None,
            ))];
        }
        if !f32le.len().is_multiple_of(4) {
            return vec![Out::Worker(wire::error(
                &format!("audio frame of {} bytes is not f32le samples", f32le.len()),
                None,
            ))];
        }
        if f32le.is_empty() {
            return Vec::new();
        }
        let samples: Vec<f32> = f32le
            .chunks_exact(4)
            .map(|chunk| {
                let sample = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                if sample.is_finite() {
                    sample.clamp(-1.0, 1.0)
                } else {
                    0.0
                }
            })
            .collect();
        self.resampled.clear();
        self.resampler.process(&samples, &mut self.resampled);
        let mut out = Vec::new();
        if self.resampled.is_empty() {
            return out;
        }
        out.push(Out::UpstreamAudio(
            self.resampled
                .iter()
                .flat_map(|s| {
                    let clean = if s.is_finite() { *s } else { 0.0 };
                    clean.to_le_bytes()
                })
                .collect(),
        ));
        let open = self
            .utterance
            .as_ref()
            .is_some_and(|u| u.phase == Phase::Open);
        if open {
            let sent = u64::try_from(self.resampled.len()).unwrap_or(u64::MAX);
            self.since_text = self.since_text.saturating_add(sent);
            self.since_open = self.since_open.saturating_add(sent);
            if self.text_gap.is_some_and(|gap| self.since_text >= gap)
                || self.max_utterance.is_some_and(|max| self.since_open >= max)
            {
                self.end_utterance(&mut out);
            }
        }
        out
    }

    /// A text frame from the gateway: `getstatus` is answered here and `stop` is mynah's `reset`. `setlanguage` and
    /// anything else change nothing, as the Parakeet worker ignores them: mynah's locale is the `lang=` the shim opened
    /// the stream with, and a `reset` with a new one would drop the audio in hand.
    #[must_use]
    pub fn on_worker_text(&mut self, text: &str) -> Vec<Out> {
        if text.len() > wire::MAX_CONTROL_FRAME_BYTES {
            return vec![Out::Worker(wire::error(
                "control frame exceeds size limit",
                None,
            ))];
        }
        let Ok(message) = serde_json::from_str::<Value>(text) else {
            return vec![Out::Worker(wire::error("control frame is not JSON", None))];
        };
        match message.get("type").and_then(Value::as_str) {
            Some("getstatus") => vec![Out::Worker(wire::ready(READY))],
            Some("stop") => {
                self.utterance = None;
                self.since_text = 0;
                self.stale = true;
                // The request the flush was for is gone: nothing is owed an answer.
                self.flush_pending = false;
                vec![Out::UpstreamText(r#"{"type":"reset"}"#.to_string())]
            }
            Some("flush") => self.flush(),
            _ => Vec::new(),
        }
    }

    /// A text frame from mynah, mapped to the worker wire.
    #[must_use]
    pub fn on_upstream_text(&mut self, text: &str) -> Vec<Out> {
        if text.len() > wire::MAX_UPSTREAM_FRAME_BYTES {
            return vec![Out::Worker(wire::error(
                "mynah-asr frame exceeds size limit",
                None,
            ))];
        }
        let Ok(frame) = serde_json::from_str::<Value>(text) else {
            return vec![Out::Worker(wire::error(
                "mynah-asr sent a frame that is not JSON",
                None,
            ))];
        };
        match frame.get("type").and_then(Value::as_str) {
            Some("delta") => {
                // A v1 frame has no window; it is taken as the fresh stream's. A present non-zero, negative,
                // or non-finite/non-numeric t0 must never clear stale state.
                let is_fresh_t0 = match frame.get("t0") {
                    None | Some(Value::Null) => true,
                    Some(v) => v.as_f64().is_some_and(|t| t.is_finite() && t == 0.0),
                };
                if self.stale {
                    if !is_fresh_t0 {
                        return Vec::new();
                    }
                    self.stale = false;
                }
                let delta = frame
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                self.delta(delta)
            }
            Some("eou") if !self.stale => {
                let mut out = Vec::new();
                if self
                    .utterance
                    .as_ref()
                    .is_some_and(|u| u.phase == Phase::Open)
                {
                    self.end_utterance(&mut out);
                }
                out
            }
            Some("done") if !self.stale => self.done(),
            Some("error") => vec![Out::Worker(wire::error(
                &upstream_error_words(&frame),
                None,
            ))],
            _ => Vec::new(),
        }
    }

    /// The gateway's `flush` asks for the final of what it has sent. An open utterance
    /// ends as an `eou` would end it (speech end, `finalize`) and `flushed` follows the final mynah's `done` joins; one
    /// already finalizing is waited for; with none open there is nothing more to come, so `flushed` goes out now.
    fn flush(&mut self) -> Vec<Out> {
        let mut out = Vec::new();
        let phase = self.utterance.as_ref().map(|u| u.phase);
        if phase == Some(Phase::Open) {
            self.end_utterance(&mut out);
        }
        if phase.is_some() {
            self.flush_pending = true;
        } else {
            out.push(Out::Worker(wire::flushed()));
        }
        out
    }

    fn delta(&mut self, delta: &str) -> Vec<Out> {
        let mut out = Vec::new();
        if delta.is_empty() {
            return out;
        }
        let utterance = self.utterance.get_or_insert_with(|| {
            let utterance_id = self.next_utterance_id;
            self.next_utterance_id = self.next_utterance_id.checked_add(1).unwrap_or(1);
            self.since_open = 0;
            out.push(Out::Worker(wire::status("speech start", utterance_id)));
            Utterance {
                utterance_id,
                phase: Phase::Open,
                text: String::new(),
            }
        });
        if utterance.text.len() < MAX_UTTERANCE_BYTES {
            let room = MAX_UTTERANCE_BYTES - utterance.text.len();
            utterance.text.push_str(wire::truncate_utf8(delta, room));
        }
        if utterance.phase == Phase::Open {
            self.since_text = 0;
            let running = utterance.text.trim();
            if !running.is_empty() {
                out.push(Out::Worker(wire::interim(running, utterance.utterance_id)));
            }
        }
        out
    }

    /// Speech end for the open utterance, and mynah asked to flush its tail and send `done`.
    fn end_utterance(&mut self, out: &mut Vec<Out>) {
        let Some(utterance) = self.utterance.as_mut() else {
            return;
        };
        utterance.phase = Phase::Finalizing;
        self.since_text = 0;
        out.push(Out::Worker(wire::status(
            "speech end",
            utterance.utterance_id,
        )));
        out.push(Out::UpstreamText(r#"{"type":"finalize"}"#.to_string()));
    }

    /// mynah's `done` settles the utterance, whether the shim asked for it (`finalize`) or mynah ended the stream
    /// itself (`audio_limit`, a close). The gateway reads a final as speech end and then final.
    fn done(&mut self) -> Vec<Out> {
        let mut out = self.settle();
        // The final (if any) is ahead of the answer to the gateway's flush.
        if std::mem::take(&mut self.flush_pending) {
            out.push(Out::Worker(wire::flushed()));
        }
        out
    }

    fn settle(&mut self) -> Vec<Out> {
        let Some(utterance) = self.utterance.take() else {
            return Vec::new();
        };
        self.since_text = 0;
        let text = utterance.text.trim();
        if text.is_empty() {
            return match utterance.phase {
                Phase::Open => vec![Out::Worker(wire::status(
                    "speech end",
                    utterance.utterance_id,
                ))],
                Phase::Finalizing => Vec::new(),
            };
        }
        vec![Out::Worker(wire::final_text(text, utterance.utterance_id))]
    }
}

/// A mynah `error` frame as one bounded line: `code: message`, either alone, or `error`.
fn upstream_error_words(frame: &Value) -> String {
    let field = |name: &str| {
        frame
            .get(name)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|text| !text.is_empty())
    };
    let words = match (field("code"), field("message")) {
        (Some(code), Some(message)) => format!("{code}: {message}"),
        (Some(code), None) => code.to_string(),
        (None, Some(message)) => message.to_string(),
        (None, None) => "error".to_string(),
    };
    format!("mynah-asr: {}", wire::one_line(&words, ERROR_CHARS))
}

impl From<Out> for CarrierOut {
    fn from(out: Out) -> Self {
        match out {
            Out::UpstreamAudio(bytes) => Self::UpstreamBinary(bytes),
            Out::UpstreamText(text) => Self::UpstreamText(text),
            Out::Worker(text) => Self::WorkerText(text),
        }
    }
}

impl ShimMapper for Mapper {
    fn on_worker_audio(&mut self, bytes: &[u8]) -> Vec<CarrierOut> {
        Self::on_worker_audio(self, bytes)
            .into_iter()
            .map(Into::into)
            .collect()
    }

    fn on_worker_text(&mut self, text: &str) -> Vec<CarrierOut> {
        Self::on_worker_text(self, text)
            .into_iter()
            .map(Into::into)
            .collect()
    }

    fn on_upstream_text(&mut self, text: &str) -> Vec<CarrierOut> {
        Self::on_upstream_text(self, text)
            .into_iter()
            .map(Into::into)
            .collect()
    }
}
