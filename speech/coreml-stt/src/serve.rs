// Copyright (c) The Vulpine authors. Licensed under MIT OR Apache-2.0 (see the
// workspace `license` field).

//! The `serve` protocol: one process keeps the bundle loaded
//! and decodes window requests read as JSON lines on stdin, answering one
//! JSON line per request on stdout, in order.
//!
//! ```text
//! <- {"op":"ready","load_ms":812.4,"protocol":1}          once, after the load
//! -> {"id":"clip/3","wav_path":"/…/clips/0003.wav","sample_rate":16000}
//! <- {"id":"clip/3","text":"…","words":[{"w":"…","t0":0.32,"t1":0.61}],"decode_ms":41.2,"audio_s":3.9}
//! -> {"id":7,"pcm_f32le_path":"/…/w.f32","sample_rate":16000}
//! <- {"id":7,"error":{"kind":"audio_unreadable","message":"…"}}
//! -> {"op":"quit"}
//! ```
//!
//! A request is `{id, wav_path | pcm_f32le_path, sample_rate}`; `id` is any
//! JSON scalar and comes back as given. Every failure is a typed error on
//! that request's line (`bad_request`, `unsupported_sample_rate`,
//! `audio_unreadable`, `decode_failed`), never a crash: the loop only ends on
//! `{"op":"quit"}`, end of input, or a write failure (the reader went away).
//! Word times are seconds from the start of the request's audio.
//!
//! The loop is generic over the decoder and the audio reader so the protocol
//! is tested with stubs; the real `Recognizer` and the WAV reader live in the
//! binary (the library never reads files itself).

use std::io::{BufRead, Write};
use std::path::{Component, Path, PathBuf};
use std::time::Instant;

use serde::Serialize;
use serde_json::Value;

use crate::{words_from_tokens, Transcript};

/// The one sample rate the decoder takes.
pub const SERVE_SAMPLE_RATE: u32 = 16_000;
/// Bumped only on a breaking change to the line shapes.
pub const SERVE_PROTOCOL: u32 = 1;
/// Maximum JSON request line length accepted by [`serve_loop`].
pub const MAX_SERVE_LINE_BYTES: usize = 64 * 1024;

/// Where a request's audio is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AudioSource {
    /// A 16 kHz mono WAV (PCM16/PCM32/float).
    Wav(PathBuf),
    /// Raw little-endian f32 samples, 16 kHz mono, no header.
    PcmF32le(PathBuf),
}

/// One parsed line.
#[derive(Debug, Clone, PartialEq)]
pub enum ServeLine {
    Decode { id: Value, source: AudioSource },
    Quit,
}

/// A typed per-request failure.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ServeError {
    pub kind: &'static str,
    pub message: String,
}

impl ServeError {
    pub fn new(kind: &'static str, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }
}

/// A word on the reply line.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ServeWord {
    pub w: String,
    pub t0: f64,
    pub t1: f64,
}

/// Reads a request's audio as 16 kHz mono floats in `[-1, 1]`.
pub trait AudioReader {
    fn read(&mut self, source: &AudioSource) -> Result<Vec<f32>, ServeError>;
}

/// Decodes one window of 16 kHz mono floats.
pub trait WindowDecoder {
    fn decode(&mut self, pcm16k: &[f32]) -> anyhow::Result<Transcript>;
}

/// What the loop did, for the caller's exit line.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ServeSummary {
    pub requests: usize,
    pub decoded: usize,
    pub errors: usize,
    /// True when `{"op":"quit"}` ended the loop (false: end of input).
    pub quit: bool,
}

/// Maximum byte length of an audio path in a serve request.
pub const MAX_SERVE_PATH_BYTES: usize = 4096;
/// Maximum byte length of a string request id in a serve request.
pub const MAX_SERVE_ID_BYTES: usize = 1024;
/// Maximum bytes drained from an oversized line before failing the stream closed (16 MiB).
const MAX_OVERSIZED_DRAIN_BYTES: usize = 16 * 1024 * 1024;

fn has_forbidden_char(c: char) -> bool {
    c.is_control()
        || matches!(
            c,
            '\u{061C}'
                | '\u{200E}'
                | '\u{200F}'
                | '\u{2028}'..='\u{202E}'
                | '\u{2066}'..='\u{2069}'
        )
}

fn valid_serve_path(p: &str) -> bool {
    !p.is_empty()
        && p.len() <= MAX_SERVE_PATH_BYTES
        && !p.chars().any(has_forbidden_char)
        && !Path::new(p)
            .components()
            .any(|c| matches!(c, Component::ParentDir))
}

/// Parse one input line. `Err` carries the request id when one could be read,
/// so the error line still names its request.
pub fn parse_line(line: &str) -> Result<ServeLine, (Value, ServeError)> {
    let v: Value = serde_json::from_str(line).map_err(|e| {
        (
            Value::Null,
            ServeError::new("bad_request", format!("not JSON: {e}")),
        )
    })?;
    let Some(obj) = v.as_object() else {
        return Err((
            Value::Null,
            ServeError::new("bad_request", "a request is a JSON object"),
        ));
    };
    if let Some(op) = obj.get("op") {
        return match op.as_str() {
            Some("quit") => Ok(ServeLine::Quit),
            _ => Err((
                obj.get("id").cloned().unwrap_or(Value::Null),
                ServeError::new("bad_request", format!("unknown op {op}")),
            )),
        };
    }
    let id = obj.get("id").cloned().unwrap_or(Value::Null);
    if !(id.is_string() || id.is_number()) {
        return Err((
            id,
            ServeError::new("bad_request", "id must be a string or a number"),
        ));
    }
    if let Some(s) = id.as_str() {
        if s.len() > MAX_SERVE_ID_BYTES || s.chars().any(has_forbidden_char) {
            return Err((
                Value::Null,
                ServeError::new(
                    "bad_request",
                    "id exceeds byte limit or contains control or bidi characters",
                ),
            ));
        }
    }
    let path = |key: &str| obj.get(key).and_then(Value::as_str);
    let source = match (path("wav_path"), path("pcm_f32le_path")) {
        (Some(p), None) => {
            if !valid_serve_path(p) {
                return Err((id, ServeError::new("bad_request", "wav_path is invalid")));
            }
            AudioSource::Wav(PathBuf::from(p))
        }
        (None, Some(p)) => {
            if !valid_serve_path(p) {
                return Err((
                    id,
                    ServeError::new("bad_request", "pcm_f32le_path is invalid"),
                ));
            }
            AudioSource::PcmF32le(PathBuf::from(p))
        }
        (Some(_), Some(_)) => {
            return Err((
                id,
                ServeError::new("bad_request", "give wav_path or pcm_f32le_path, not both"),
            ))
        }
        (None, None) => {
            return Err((
                id,
                ServeError::new("bad_request", "wav_path or pcm_f32le_path is required"),
            ))
        }
    };
    match obj.get("sample_rate").and_then(Value::as_u64) {
        Some(rate) if rate == u64::from(SERVE_SAMPLE_RATE) => {}
        Some(rate) => {
            return Err((
                id,
                ServeError::new(
                    "unsupported_sample_rate",
                    format!("{rate} Hz; the decoder takes {SERVE_SAMPLE_RATE} Hz"),
                ),
            ))
        }
        None => {
            return Err((
                id,
                ServeError::new("bad_request", "sample_rate is required"),
            ))
        }
    }
    Ok(ServeLine::Decode { id, source })
}

fn round_nonneg_finite(v: f64, scale: f64) -> f64 {
    if !v.is_finite() || v < 0.0 {
        return 0.0;
    }
    let scaled = (v * scale).round() / scale;
    if scaled.is_finite() && scaled >= 0.0 {
        scaled
    } else {
        0.0
    }
}

/// The reply for a decoded window.
pub fn reply_line(id: &Value, tr: &Transcript, decode_ms: f64, audio_s: f64) -> Value {
    let words: Vec<ServeWord> = words_from_tokens(&tr.tokens)
        .into_iter()
        .map(|w| ServeWord {
            w: w.text,
            t0: w.start_ms as f64 / 1000.0,
            t1: w.end_ms as f64 / 1000.0,
        })
        .collect();
    let decode_ms = round_nonneg_finite(decode_ms, 10.0);
    let audio_s = round_nonneg_finite(audio_s, 1000.0);
    serde_json::json!({
        "id": id,
        "text": tr.text.trim(),
        "words": words,
        "decode_ms": decode_ms,
        "audio_s": audio_s,
    })
}

/// The reply for a failed request.
pub fn error_line(id: &Value, err: &ServeError) -> Value {
    serde_json::json!({ "id": id, "error": err })
}

/// The first line, written once the bundle is loaded.
pub fn ready_line(load_ms: f64) -> Value {
    let load_ms = round_nonneg_finite(load_ms, 10.0);
    serde_json::json!({
        "op": "ready",
        "protocol": SERVE_PROTOCOL,
        "load_ms": load_ms,
    })
}

fn write_line(out: &mut impl Write, v: &Value) -> std::io::Result<()> {
    serde_json::to_writer(&mut *out, v)?;
    out.write_all(b"\n")?;
    out.flush()
}

fn read_bounded_line(
    input: &mut impl BufRead,
    max_bytes: usize,
) -> std::io::Result<Option<Result<String, &'static str>>> {
    let mut buf = Vec::new();
    let mut oversized = false;
    let mut drained = 0usize;
    loop {
        let avail = input.fill_buf()?;
        if avail.is_empty() {
            if buf.is_empty() && !oversized {
                return Ok(None);
            }
            break;
        }
        let nl = avail.iter().position(|&b| b == b'\n');
        let take = nl.map_or(avail.len(), |i| i + 1);
        let chunk = &avail[..nl.unwrap_or(avail.len())];
        if !oversized {
            if buf.len().saturating_add(chunk.len()) > max_bytes {
                oversized = true;
                drained = buf.len().saturating_add(take);
                buf.clear();
            } else {
                buf.extend_from_slice(chunk);
            }
        } else {
            drained = drained.saturating_add(take);
            if drained > MAX_OVERSIZED_DRAIN_BYTES {
                input.consume(take);
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "oversized serve line exceeded drain limit without newline",
                ));
            }
        }
        input.consume(take);
        if nl.is_some() {
            break;
        }
    }
    if oversized {
        return Ok(Some(Err("request line exceeds byte limit")));
    }
    if buf.ends_with(b"\r") {
        buf.pop();
    }
    match String::from_utf8(buf) {
        Ok(line) => Ok(Some(Ok(line))),
        Err(_) => Ok(Some(Err("request line is not valid UTF-8"))),
    }
}

/// Run the request loop until quit or end of input. Blank lines are skipped.
/// Only an I/O failure on the streams themselves is an `Err`.
pub fn serve_loop(
    mut input: impl BufRead,
    mut out: impl Write,
    decoder: &mut impl WindowDecoder,
    audio: &mut impl AudioReader,
) -> std::io::Result<ServeSummary> {
    let mut summary = ServeSummary::default();
    while let Some(next) = read_bounded_line(&mut input, MAX_SERVE_LINE_BYTES)? {
        let line = match next {
            Ok(line) => line,
            Err(msg) => {
                summary.requests += 1;
                summary.errors += 1;
                write_line(
                    &mut out,
                    &error_line(&Value::Null, &ServeError::new("bad_request", msg)),
                )?;
                continue;
            }
        };
        if line.trim().is_empty() {
            continue;
        }
        let reply = match parse_line(&line) {
            Ok(ServeLine::Quit) => {
                summary.quit = true;
                break;
            }
            Err((id, err)) => {
                summary.requests += 1;
                summary.errors += 1;
                error_line(&id, &err)
            }
            Ok(ServeLine::Decode { id, source }) => {
                summary.requests += 1;
                match audio.read(&source) {
                    Err(err) => {
                        summary.errors += 1;
                        error_line(&id, &err)
                    }
                    Ok(pcm) => {
                        let audio_s = pcm.len() as f64 / f64::from(SERVE_SAMPLE_RATE);
                        let t = Instant::now();
                        match decoder.decode(&pcm) {
                            Ok(tr) => {
                                summary.decoded += 1;
                                reply_line(&id, &tr, t.elapsed().as_secs_f64() * 1000.0, audio_s)
                            }
                            Err(e) => {
                                summary.errors += 1;
                                error_line(&id, &ServeError::new("decode_failed", format!("{e:#}")))
                            }
                        }
                    }
                }
            }
        };
        write_line(&mut out, &reply)?;
    }
    Ok(summary)
}

pub const MAX_PCM_F32LE_BYTES: usize = 64 * 1024 * 1024;

/// Raw little-endian f32 bytes to samples. A length that is not a multiple of
/// four, exceeds [`MAX_PCM_F32LE_BYTES`], or carries non-finite samples is
/// refused.
pub fn pcm_f32le_samples(bytes: &[u8]) -> Result<Vec<f32>, ServeError> {
    if bytes.len() > MAX_PCM_F32LE_BYTES {
        return Err(ServeError::new(
            "audio_unreadable",
            format!(
                "{} bytes exceeds the {MAX_PCM_F32LE_BYTES}-byte PCM limit",
                bytes.len()
            ),
        ));
    }
    if !bytes.len().is_multiple_of(4) {
        return Err(ServeError::new(
            "audio_unreadable",
            format!("{} bytes is not a whole number of f32 samples", bytes.len()),
        ));
    }
    let mut samples = Vec::with_capacity(bytes.len() / 4);
    for c in bytes.chunks_exact(4) {
        let s = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        if !s.is_finite() {
            return Err(ServeError::new(
                "audio_unreadable",
                "PCM buffer contains non-finite f32 sample",
            ));
        }
        samples.push(s);
    }
    Ok(samples)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TokenSpan;
    use std::collections::HashMap;

    /// Echoes the window length as text and fails on an empty window.
    struct StubDecoder {
        calls: usize,
    }

    impl WindowDecoder for StubDecoder {
        fn decode(&mut self, pcm: &[f32]) -> anyhow::Result<Transcript> {
            self.calls += 1;
            if pcm.is_empty() {
                anyhow::bail!("empty window");
            }
            Ok(Transcript {
                text: format!(" n{}", pcm.len()),
                tokens: vec![
                    TokenSpan {
                        text: " n".into(),
                        start_s: 0.08,
                        end_s: 0.16,
                        prob: 1.0,
                    },
                    TokenSpan {
                        text: format!("{}", pcm.len()),
                        start_s: 0.16,
                        end_s: 0.24,
                        prob: 1.0,
                    },
                ],
            })
        }
    }

    struct StubAudio(HashMap<PathBuf, Vec<f32>>);

    impl AudioReader for StubAudio {
        fn read(&mut self, source: &AudioSource) -> Result<Vec<f32>, ServeError> {
            let p = match source {
                AudioSource::Wav(p) | AudioSource::PcmF32le(p) => p,
            };
            self.0.get(p).cloned().ok_or_else(|| {
                ServeError::new("audio_unreadable", format!("{} missing", p.display()))
            })
        }
    }

    fn run(input: &str) -> (Vec<Value>, ServeSummary, usize) {
        let mut audio = StubAudio(HashMap::from([
            (PathBuf::from("a.wav"), vec![0.0; 16_000]),
            (PathBuf::from("b.f32"), vec![0.0; 8_000]),
            (PathBuf::from("empty.wav"), vec![]),
        ]));
        let mut dec = StubDecoder { calls: 0 };
        let mut out = Vec::new();
        let summary = serve_loop(input.as_bytes(), &mut out, &mut dec, &mut audio).unwrap();
        let lines = String::from_utf8(out)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        (lines, summary, dec.calls)
    }

    #[test]
    fn answers_in_order_with_words_and_ids_as_given() {
        let (lines, summary, calls) = run(concat!(
            r#"{"id":"near/0","wav_path":"a.wav","sample_rate":16000}"#,
            "\n",
            r#"{"id":7,"pcm_f32le_path":"b.f32","sample_rate":16000}"#,
            "\n",
        ));
        assert_eq!(calls, 2);
        assert_eq!(summary.decoded, 2);
        assert!(!summary.quit, "end of input, not quit");
        assert_eq!(lines[0]["id"], "near/0");
        assert_eq!(lines[0]["text"], "n16000");
        assert_eq!(lines[0]["words"][0]["w"], "n16000");
        assert_eq!(lines[0]["words"][0]["t0"], 0.08);
        assert_eq!(lines[0]["words"][0]["t1"], 0.24);
        assert_eq!(lines[0]["audio_s"], 1.0);
        assert!(lines[0]["decode_ms"].is_number());
        assert_eq!(lines[1]["id"], 7);
        assert_eq!(lines[1]["text"], "n8000");
    }

    #[test]
    fn errors_are_typed_per_request_and_the_loop_continues() {
        let (lines, summary, calls) = run(concat!(
            "not json\n",
            r#"{"id":1,"wav_path":"a.wav","sample_rate":44100}"#,
            "\n",
            r#"{"id":2,"wav_path":"missing.wav","sample_rate":16000}"#,
            "\n",
            r#"{"id":3,"wav_path":"empty.wav","sample_rate":16000}"#,
            "\n",
            r#"{"id":4,"sample_rate":16000}"#,
            "\n",
            r#"{"id":5,"wav_path":"a.wav","pcm_f32le_path":"b.f32","sample_rate":16000}"#,
            "\n",
            r#"{"id":6,"wav_path":"a.wav"}"#,
            "\n",
            r#"{"id":{"x":1},"wav_path":"a.wav","sample_rate":16000}"#,
            "\n",
            r#"{"op":"reload","id":9}"#,
            "\n",
            r#"{"id":10,"wav_path":"a.wav","sample_rate":16000}"#,
            "\n",
        ));
        let kinds: Vec<&str> = lines
            .iter()
            .map(|l| l["error"]["kind"].as_str().unwrap_or("ok"))
            .collect();
        assert_eq!(
            kinds,
            [
                "bad_request",
                "unsupported_sample_rate",
                "audio_unreadable",
                "decode_failed",
                "bad_request",
                "bad_request",
                "bad_request",
                "bad_request",
                "bad_request",
                "ok",
            ]
        );
        assert_eq!(lines[0]["id"], Value::Null);
        assert_eq!(lines[1]["id"], 1);
        assert_eq!(lines[8]["id"], 9);
        assert_eq!(lines[9]["text"], "n16000");
        assert_eq!(summary.requests, 10);
        assert_eq!(summary.errors, 9);
        assert_eq!(calls, 2, "only the readable windows reach the decoder");
    }

    #[test]
    fn quit_ends_the_loop_and_later_lines_are_not_read() {
        let (lines, summary, calls) = run(concat!(
            "\n",
            r#"{"id":"a","wav_path":"a.wav","sample_rate":16000}"#,
            "\n",
            r#"{"op":"quit"}"#,
            "\n",
            r#"{"id":"b","wav_path":"a.wav","sample_rate":16000}"#,
            "\n",
        ));
        assert!(summary.quit);
        assert_eq!(lines.len(), 1);
        assert_eq!(calls, 1);
    }

    #[test]
    fn ready_line_and_raw_pcm() {
        let r = ready_line(812.44);
        assert_eq!(r["op"], "ready");
        assert_eq!(r["protocol"], SERVE_PROTOCOL);
        assert_eq!(r["load_ms"], 812.4);
        let bytes: Vec<u8> = [0.5f32, -0.25]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        assert_eq!(pcm_f32le_samples(&bytes).unwrap(), vec![0.5, -0.25]);
        assert_eq!(
            pcm_f32le_samples(&bytes[..5]).unwrap_err().kind,
            "audio_unreadable"
        );
    }
}
