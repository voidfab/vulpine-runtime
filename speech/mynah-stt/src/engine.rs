//! What the helper needs from a streaming recognizer, with no FFI in sight: mynah's result callbacks as values.
//!
//! `mynah_asr_stream_feed` and `mynah_asr_stream_finish` call back once per text delta (a Nemotron delta is final and
//! carries only the new text) and once per endpoint when a Silero VAD is attached (`is_eou`, empty text, `t1` the time
//! speech stopped). [`crate::ffi`] turns those callbacks into [`Event`]s; a test feeds recorded ones.

use std::{error::Error, fmt};

/// One result callback of a mynah stream.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    /// New text, appended to what the stream emitted before; `(t0, t1]` is the audio window it covers, in seconds
    /// from the stream's start (a fresh stream, and a stream after a reset, starts at 0).
    Delta { text: String, t0: f64, t1: f64 },
    /// The VAD saw the utterance end at `t`, in seconds from the stream's start.
    Eou { t: f64 },
}

/// A call into the recognizer failed (mynah returned -1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineError {
    /// Which call: `feed`, `finish` or `reset`.
    pub call: &'static str,
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "mynah_asr_stream_{} failed", self.call)
    }
}

impl Error for EngineError {}

/// One open recognizer stream: 16 kHz mono f32 in, [`Event`]s out, in the order mynah's callbacks came.
pub trait Stream {
    /// Feeds samples; the deltas and endpoints this audio completes are appended to `events`.
    ///
    /// # Errors
    /// The recognizer refused the audio.
    fn feed(&mut self, samples: &[f32], events: &mut Vec<Event>) -> Result<(), EngineError>;

    /// Flushes the tail (the last chunk padded); its deltas, and a closing endpoint, are appended to `events`.
    ///
    /// # Errors
    /// The recognizer failed on the tail.
    fn finish(&mut self, events: &mut Vec<Event>) -> Result<(), EngineError>;

    /// Starts a new utterance on the same stream: every cache, the decoder, the VAD and the stream clock go back to
    /// what open gave, so the next delta's `t0` is 0.
    ///
    /// # Errors
    /// The recognizer refused the reset.
    fn reset(&mut self) -> Result<(), EngineError>;
}
