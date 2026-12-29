//! The frame mapper between the STT worker wire and an OpenAI Realtime transcription session; no I/O.
//!
//! The gateway side is the STT worker wire (the `stt_shim_wire` crate):
//! binary frames of f32le mono PCM at 24 kHz in, `setlanguage`, `getstatus` and `stop` text in; `status` speech
//! start and end, `interim`, `final` and `error` out, every speech event under a numeric `utteranceId`. The server
//! side is the Realtime transcription session as speech.cpp, LocalAI, paddock and mlx-audio speak it: `input_audio_buffer.append` of s16
//! base64 and `.clear` out; `speech_started`, `speech_stopped`, `committed`, `transcription.delta`, `.completed`,
//! `.failed` and `error` in, one string `item_id` per utterance.
//!
//! The rules that follow from how those servers behave:
//!
//! - an utterance's first event, whichever it is, opens it: a delta that arrives before its `speech_started` (or a
//!   server that sends none) gets a speech start synthesized, so the gateway's hold and barge logic is not late;
//! - deltas only add text, so `interim` carries the running text of the open utterance; deltas after the utterance
//!   stopped are kept but not sent, since its `final` supersedes them a moment later;
//! - a `stop` is `input_audio_buffer.clear`, and every item the session had seen is retired: a committed item still
//!   completes after a clear (speech.cpp, LocalAI), and that late `completed` is dropped, as is anything else for it;
//! - a `speech_started` with an empty `item_id` (LocalAI) opens an anonymous utterance that takes the first item id a
//!   later `committed`, delta or completion names; a `committed` for an item the shim never opened belongs to audio a
//!   `stop` dropped, and retires that item;
//! - a `speech_started` on an item whose utterance already stopped opens a second utterance under the same item id
//!   (paddock renews its item only after the completion).

use std::collections::VecDeque;

use base64::{engine::general_purpose::STANDARD, Engine as _};
use serde_json::{json, Value};
use stt_shim_wire::{
    carrier::{CarrierOut, ShimMapper},
    wire,
};

/// The STT worker wire's one audio format: f32le mono at this rate, which the Realtime servers take as s16.
pub const SAMPLE_RATE_HZ: u32 = 24_000;

/// The `server_vad` silence that ends an utterance (OpenAI's default). Sent explicitly: LocalAI reads a missing
/// `silence_duration_ms` as 0.
pub const SILENCE_DURATION_MS: u32 = 500;

/// Items retired by a `stop` that the mapper still recognizes; older ones have long since completed or never will.
const RETIRED_ITEMS: usize = 64;

/// Utterances kept at once; past this the oldest stopped one is forgotten (a server that never completes it).
const KEPT_UTTERANCES: usize = 32;

/// An upstream error's words, at most this many characters, on one line.
const ERROR_CHARS: usize = 200;

/// Bound accumulated utterance text so a runaway server cannot exhaust memory.
const MAX_UTTERANCE_BYTES: usize = 256 * 1024;

/// Bound `item_id` length so a runaway server cannot exhaust memory in `utterances` / `retired`.
const MAX_ITEM_ID_BYTES: usize = 256;

/// Bound `language` and `model` tags sent in `session.update`.
const MAX_TAG_BYTES: usize = 128;

fn valid_language_tag(tag: &str) -> bool {
    !tag.is_empty()
        && tag.len() <= 64
        && !tag.starts_with(['-', '_'])
        && !tag.ends_with(['-', '_'])
        && !tag.contains("--")
        && tag
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
}

fn valid_item_id(id: &str) -> bool {
    id.len() <= MAX_ITEM_ID_BYTES
        && !id
            .chars()
            .any(|c| c.is_control() || wire::is_bidi_control(c))
}

/// One message the mapper asks its carrier to send.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Out {
    /// A JSON text for the Realtime server.
    Upstream(String),
    /// A JSON text for the gateway, on the STT worker wire.
    Worker(String),
}

/// What the shim's `session.update` asks of the server.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionConfig {
    /// A BCP-47 tag, or `None` to leave the language to the model.
    pub language: Option<String>,
    /// The server's transcription model id, or `None` for the one it holds (LocalAI needs its pipeline's name).
    pub model: Option<String>,
}

impl Default for SessionConfig {
    /// English, the language the gateway's `setlanguage` asks for at connect, and the server's own model.
    fn default() -> Self {
        Self {
            language: Some("en".to_string()),
            model: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// Speech start sent; speech end not yet.
    Open,
    /// Speech end sent; the final not yet.
    Stopped,
}

#[derive(Debug, Clone)]
struct Utterance {
    /// Empty while anonymous (a LocalAI `speech_started`), until a later event names the item.
    item_id: String,
    utterance_id: u32,
    phase: Phase,
    /// The deltas so far, joined as they came.
    text: String,
}

/// The state of one worker connection bridged to one Realtime session.
#[derive(Debug, Clone)]
pub struct Mapper {
    config: SessionConfig,
    next_utterance_id: u32,
    utterances: Vec<Utterance>,
    retired: VecDeque<String>,
    /// The gateway sent `flush` and its answer (`flushed`) has not gone out.
    flush_pending: bool,
    /// The server answered the flush's `input_audio_buffer.commit` (an item committed, or an empty buffer).
    flush_committed: bool,
}

impl Default for Mapper {
    fn default() -> Self {
        Self::new(SessionConfig::default())
    }
}

impl Mapper {
    /// A mapper for one connection; empty strings in `config` count as unset.
    #[must_use]
    pub fn new(config: SessionConfig) -> Self {
        let clean = |value: Option<String>| {
            value
                .map(|text| wire::one_line(&text, MAX_TAG_BYTES))
                .filter(|text| !text.is_empty())
        };
        Self {
            config: SessionConfig {
                language: config.language.filter(|tag| valid_language_tag(tag)),
                model: clean(config.model),
            },
            next_utterance_id: 1,
            utterances: Vec::new(),
            retired: VecDeque::new(),
            flush_pending: false,
            flush_committed: false,
        }
    }

    /// The `session.update` that opens the session: a transcription session of 16-bit PCM at 24 kHz with
    /// `server_vad`, in the GA shape all four servers read.
    #[must_use]
    pub fn session_update(&self) -> String {
        let mut transcription = serde_json::Map::new();
        if let Some(model) = &self.config.model {
            transcription.insert("model".to_string(), json!(model));
        }
        if let Some(language) = &self.config.language {
            transcription.insert("language".to_string(), json!(language));
        }
        json!({
            "type": "session.update",
            "session": {
                "type": "transcription",
                "audio": {
                    "input": {
                        "format": { "type": "audio/pcm", "rate": SAMPLE_RATE_HZ },
                        "transcription": transcription,
                        "turn_detection": {
                            "type": "server_vad",
                            "silence_duration_ms": SILENCE_DURATION_MS,
                        },
                    },
                },
            },
        })
        .to_string()
    }

    /// A binary frame from the gateway: f32le samples become one `input_audio_buffer.append` of s16 base64.
    #[must_use]
    pub fn on_worker_audio(&mut self, f32le: &[u8]) -> Vec<Out> {
        if f32le.len() > wire::MAX_AUDIO_FRAME_BYTES {
            return vec![worker_error("audio frame exceeds size limit", None)];
        }
        if !f32le.len().is_multiple_of(4) {
            return vec![worker_error(
                &format!("audio frame of {} bytes is not f32le samples", f32le.len()),
                None,
            )];
        }
        if f32le.is_empty() {
            return Vec::new();
        }
        let s16 = f32le_to_s16le(f32le);
        vec![Out::Upstream(
            json!({ "type": "input_audio_buffer.append", "audio": STANDARD.encode(s16) })
                .to_string(),
        )]
    }

    /// A text frame from the gateway: `setlanguage`, `getstatus` or `stop`; anything else is ignored, as the
    /// Parakeet worker ignores it.
    #[must_use]
    pub fn on_worker_text(&mut self, text: &str) -> Vec<Out> {
        if text.len() > wire::MAX_CONTROL_FRAME_BYTES {
            return vec![worker_error("control frame exceeds size limit", None)];
        }
        let Ok(message) = serde_json::from_str::<Value>(text) else {
            return vec![worker_error("control frame is not JSON", None)];
        };
        match message.get("type").and_then(Value::as_str) {
            Some("setlanguage") => {
                let language = match message.get("lang") {
                    None | Some(Value::Null) => None,
                    Some(Value::String(tag))
                        if tag.is_empty() || tag.bytes().all(|b| b == b' ') =>
                    {
                        None
                    }
                    Some(Value::String(tag)) => {
                        if !valid_language_tag(tag) {
                            return vec![worker_error("invalid language tag", None)];
                        }
                        Some(tag.clone())
                    }
                    Some(_) => return vec![worker_error("invalid language tag", None)],
                };
                if language == self.config.language {
                    return Vec::new();
                }
                self.config.language = language;
                vec![Out::Upstream(self.session_update())]
            }
            Some("getstatus") => vec![Out::Worker(wire::ready("realtime session ready"))],
            Some("stop") => self.stop(),
            Some("flush") => self.flush(),
            _ => Vec::new(),
        }
    }

    /// The gateway's `flush` asks for the final of the audio it has sent. The shim
    /// commits the server's buffer; `flushed` goes out once the server answered the commit and every utterance the
    /// shim knows has completed (so each final is ahead of it).
    fn flush(&mut self) -> Vec<Out> {
        self.flush_pending = true;
        self.flush_committed = false;
        vec![Out::Upstream(
            json!({ "type": "input_audio_buffer.commit" }).to_string(),
        )]
    }

    /// `flushed` after the last event that settles the flush.
    fn settle_flush(&mut self, out: &mut Vec<Out>) {
        if self.flush_pending && self.flush_committed && self.utterances.is_empty() {
            self.flush_pending = false;
            self.flush_committed = false;
            out.push(Out::Worker(wire::flushed()));
        }
    }

    /// A `stop` (the gateway's reset): clear the server's buffer and retire every item seen, so nothing of the
    /// dropped utterance, or of one committed before it, reaches the gateway.
    fn stop(&mut self) -> Vec<Out> {
        for utterance in std::mem::take(&mut self.utterances) {
            self.retire(utterance.item_id);
        }
        // The request the flush was for is gone: nothing is owed an answer.
        self.flush_pending = false;
        self.flush_committed = false;
        vec![Out::Upstream(
            json!({ "type": "input_audio_buffer.clear" }).to_string(),
        )]
    }

    fn retire(&mut self, item_id: String) {
        if item_id.is_empty() || self.retired.contains(&item_id) {
            return;
        }
        if self.retired.len() == RETIRED_ITEMS {
            self.retired.pop_front();
        }
        self.retired.push_back(item_id);
    }

    /// A text frame from the Realtime server, mapped to the worker wire.
    #[must_use]
    pub fn on_upstream_text(&mut self, text: &str) -> Vec<Out> {
        if text.len() > wire::MAX_UPSTREAM_FRAME_BYTES {
            return vec![worker_error(
                "realtime server frame exceeds size limit",
                None,
            )];
        }
        let Ok(event) = serde_json::from_str::<Value>(text) else {
            return vec![worker_error(
                "realtime server sent a frame that is not JSON",
                None,
            )];
        };
        let text_of = |name: &str| event.get(name).and_then(Value::as_str);
        let kind = text_of("type").unwrap_or_default();
        if kind == "error" {
            // An empty buffer answers the flush's commit: nothing is unsent, so it is no error to the gateway.
            let empty_commit = self.flush_pending
                && !self.flush_committed
                && event
                    .get("error")
                    .and_then(|e| e.get("code"))
                    .and_then(Value::as_str)
                    .is_some_and(|code| code.contains("commit_empty"));
            if empty_commit {
                self.flush_committed = true;
                let mut out = Vec::new();
                self.settle_flush(&mut out);
                return out;
            }
            return vec![worker_error(&upstream_error_words(&event), None)];
        }
        let Some(item_id) = text_of("item_id") else {
            // session.created and .updated, input_audio_buffer.cleared, conversation.item.created (.added): nothing
            // for the gateway.
            return Vec::new();
        };
        if !valid_item_id(item_id) {
            return vec![worker_error("realtime server sent invalid item_id", None)];
        }
        if self.retired.iter().any(|retired| retired == item_id) {
            return Vec::new();
        }
        let mut out = match kind {
            "input_audio_buffer.speech_started" => self.speech_started(item_id),
            "input_audio_buffer.speech_stopped" => self.speech_stopped(item_id),
            "input_audio_buffer.committed" => self.committed(item_id),
            "conversation.item.input_audio_transcription.delta" => {
                self.delta(item_id, text_of("delta").unwrap_or_default())
            }
            "conversation.item.input_audio_transcription.completed" => {
                self.completed(item_id, text_of("transcript").unwrap_or_default())
            }
            "conversation.item.input_audio_transcription.failed" => {
                self.failed(item_id, &upstream_error_words(&event))
            }
            _ => Vec::new(),
        };
        self.settle_flush(&mut out);
        out
    }

    /// The open utterance under `item_id`.
    fn open_index(&self, item_id: &str) -> Option<usize> {
        self.utterances
            .iter()
            .position(|u| u.item_id == item_id && u.phase == Phase::Open)
    }

    /// The utterance a completion settles under `item_id`: the oldest stopped one, else the open one.
    fn settled_index(&self, item_id: &str) -> Option<usize> {
        self.utterances
            .iter()
            .position(|u| u.item_id == item_id && u.phase == Phase::Stopped)
            .or_else(|| self.open_index(item_id))
    }

    /// The oldest anonymous utterance, named `item_id` from now on.
    fn adopt(&mut self, item_id: &str) -> Option<usize> {
        if item_id.is_empty() {
            return None;
        }
        let index = self.utterances.iter().position(|u| u.item_id.is_empty())?;
        self.utterances[index].item_id = item_id.to_string();
        Some(index)
    }

    /// Opens an utterance under `item_id` and says speech start. Another open utterance is ended first, since the
    /// gateway hears one speaker at a time.
    fn open(&mut self, item_id: &str, out: &mut Vec<Out>) -> usize {
        if let Some(index) = self.utterances.iter().position(|u| u.phase == Phase::Open) {
            self.utterances[index].phase = Phase::Stopped;
            out.push(status("speech end", self.utterances[index].utterance_id));
        }
        if self.utterances.len() >= KEPT_UTTERANCES {
            let oldest = self
                .utterances
                .iter()
                .position(|u| u.phase == Phase::Stopped)
                .unwrap_or(0);
            self.utterances.remove(oldest);
        }
        let utterance_id = self.next_utterance_id;
        self.next_utterance_id = self.next_utterance_id.checked_add(1).unwrap_or(1);
        out.push(status("speech start", utterance_id));
        self.utterances.push(Utterance {
            item_id: item_id.to_string(),
            utterance_id,
            phase: Phase::Open,
            text: String::new(),
        });
        self.utterances.len() - 1
    }

    fn speech_started(&mut self, item_id: &str) -> Vec<Out> {
        let mut out = Vec::new();
        if self.open_index(item_id).is_none() {
            self.open(item_id, &mut out);
        }
        out
    }

    fn speech_stopped(&mut self, item_id: &str) -> Vec<Out> {
        match self.open_index(item_id).or_else(|| self.adopt(item_id)) {
            Some(index) if self.utterances[index].phase == Phase::Open => {
                self.utterances[index].phase = Phase::Stopped;
                vec![status("speech end", self.utterances[index].utterance_id)]
            }
            _ => Vec::new(),
        }
    }

    fn committed(&mut self, item_id: &str) -> Vec<Out> {
        // The item the flush's commit made is one the shim has not seen stop (still open, or new to it); an item
        // the server's own VAD stopped and committed earlier is not the answer to it.
        let flush_answer = self.flush_pending
            && !self.flush_committed
            && self
                .settled_index(item_id)
                .is_none_or(|index| self.utterances[index].phase == Phase::Open);
        if self.settled_index(item_id).is_some() || self.adopt(item_id).is_some() {
            self.flush_committed |= flush_answer;
            // A server without speech_stopped (or one whose stop names no item) ends the utterance here.
            return self.speech_stopped(item_id);
        }
        if flush_answer {
            // Audio the server's VAD never called speech: the commit made an item of its own.
            self.flush_committed = true;
            let mut out = Vec::new();
            let index = self.open(item_id, &mut out);
            self.utterances[index].phase = Phase::Stopped;
            out.push(status("speech end", self.utterances[index].utterance_id));
            return out;
        }
        // Audio the shim never heard start: what a stop dropped before the server named it.
        self.retire(item_id.to_string());
        Vec::new()
    }

    fn delta(&mut self, item_id: &str, delta: &str) -> Vec<Out> {
        let mut out = Vec::new();
        let found = self
            .open_index(item_id)
            .or_else(|| self.settled_index(item_id))
            .or_else(|| self.adopt(item_id));
        let index = match found {
            Some(index) => index,
            None => self.open(item_id, &mut out),
        };
        let utterance = &mut self.utterances[index];
        if utterance.text.len() < MAX_UTTERANCE_BYTES {
            let room = MAX_UTTERANCE_BYTES - utterance.text.len();
            utterance.text.push_str(wire::truncate_utf8(delta, room));
        }
        let running = utterance.text.trim();
        if utterance.phase == Phase::Open && !running.is_empty() && !delta.is_empty() {
            out.push(Out::Worker(wire::interim(running, utterance.utterance_id)));
        }
        out
    }

    fn completed(&mut self, item_id: &str, transcript: &str) -> Vec<Out> {
        let mut out = Vec::new();
        let found = self.settled_index(item_id).or_else(|| self.adopt(item_id));
        let index = match found {
            Some(index) => index,
            None => self.open(item_id, &mut out),
        };
        let utterance = self.utterances.remove(index);
        let text = wire::truncate_utf8(transcript.trim(), MAX_UTTERANCE_BYTES).trim();
        if !text.is_empty() {
            // The gateway reads a final as speech stopped and then final, so an open utterance needs no
            // speech end of its own.
            out.push(Out::Worker(wire::final_text(text, utterance.utterance_id)));
        } else if utterance.phase == Phase::Open {
            out.push(status("speech end", utterance.utterance_id));
        }
        out
    }

    fn failed(&mut self, item_id: &str, words: &str) -> Vec<Out> {
        let Some(index) = self.settled_index(item_id).or_else(|| self.adopt(item_id)) else {
            return vec![worker_error(words, None)];
        };
        let utterance = self.utterances.remove(index);
        let mut out = Vec::new();
        if utterance.phase == Phase::Open {
            out.push(status("speech end", utterance.utterance_id));
        }
        out.push(worker_error(words, Some(utterance.utterance_id)));
        out
    }
}

fn status(words: &str, utterance_id: u32) -> Out {
    Out::Worker(wire::status(words, utterance_id))
}

fn worker_error(message: &str, utterance_id: Option<u32>) -> Out {
    Out::Worker(wire::error(message, utterance_id))
}

/// An upstream `error` (or a `failed` item's `error`) as one bounded line: `code: message`, either alone, or `error`.
fn upstream_error_words(event: &Value) -> String {
    let error = event.get("error");
    let field = |name: &str| {
        error
            .and_then(|e| e.get(name))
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
    format!("realtime server: {}", wire::one_line(&words, ERROR_CHARS))
}

/// f32le samples to s16le, the inverse of the gateway's s16 / 32768, so the round trip is exact.
#[must_use]
pub fn f32le_to_s16le(f32le: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(f32le.len() / 2);
    for chunk in f32le.chunks_exact(4) {
        let sample = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let scaled = (sample * 32_768.0).round().clamp(-32_768.0, 32_767.0);
        // A NaN casts to 0; the clamp keeps every other value in range.
        #[expect(
            clippy::cast_possible_truncation,
            reason = "clamped to the i16 range above"
        )]
        let value = scaled as i16;
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}

impl From<Out> for CarrierOut {
    fn from(out: Out) -> Self {
        match out {
            Out::Upstream(text) => Self::UpstreamText(text),
            Out::Worker(text) => Self::WorkerText(text),
        }
    }
}

impl ShimMapper for Mapper {
    fn on_connect(&mut self) -> Vec<CarrierOut> {
        vec![CarrierOut::UpstreamText(self.session_update())]
    }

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
