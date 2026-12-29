//! The callback-to-mapper adapter: one worker connection over one in-process mynah stream; no I/O.
//!
//! The shim's [`Mapper`] (`mynah_stt_shim`) already turns mynah's v2 frames into the STT worker wire, and the
//! helper reuses it unchanged. What changes is the other side: there is no mynah server to send audio and controls to,
//! so the adapter does what the server did, in process and in order:
//!
//! - the mapper's upstream audio is fed to the stream, and each result callback goes back into the mapper as the v2
//!   frame the server would have written for it (`delta`, or `eou` from the attached Silero VAD);
//! - the mapper's `finalize` is `finish` (the tail's deltas and its closing endpoint), then `done`, then `reset`, which
//!   is what the server did between utterances on one socket;
//! - the mapper's `reset` (the gateway's `stop`) is `reset`.
//!
//! A `final` frame's text goes through the numbers pass ([`crate::itn`]) before the wire, unless it is off.

use serde_json::{json, Value};
use stt_shim_wire::wire;

use mynah_stt_shim::mapper::{Mapper, MapperConfig, Out};

use crate::{
    engine::{EngineError, Event, Stream},
    itn,
};

/// How a final's numbers reach the wire.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Numbers {
    /// Spelled-out numbers become digits (`seven forty four pm` is `7:44 pm`).
    #[default]
    Digits,
    /// The model's words as they came.
    Spoken,
}

/// How one connection is mapped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AdapterConfig {
    /// How the mapper ends an utterance; the helper's default is mynah's `eou` only (text gap 0).
    pub mapper: MapperConfig,
    /// The numbers pass on finals.
    pub numbers: Numbers,
}

/// One worker connection bridged to one mynah stream.
#[derive(Debug)]
pub struct Adapter<S> {
    mapper: Mapper,
    stream: S,
    numbers: Numbers,
}

impl<S: Stream> Adapter<S> {
    /// An adapter over `stream`, freshly opened.
    #[must_use]
    pub fn new(stream: S, config: AdapterConfig) -> Self {
        Self {
            mapper: Mapper::new(config.mapper),
            stream,
            numbers: config.numbers,
        }
    }

    /// The stream, for the engine that owns it.
    pub fn stream_mut(&mut self) -> &mut S {
        &mut self.stream
    }

    /// A binary frame from the gateway (f32le at 24 kHz); returns the worker-wire texts to send, in order.
    #[must_use]
    pub fn on_worker_audio(&mut self, f32le: &[u8]) -> Vec<String> {
        let outs = self.mapper.on_worker_audio(f32le);
        let mut worker = Vec::new();
        self.run(outs, &mut worker);
        worker
    }

    /// A text frame from the gateway (`getstatus`, `stop`, `setlanguage`); returns the worker-wire texts to send.
    #[must_use]
    pub fn on_worker_text(&mut self, text: &str) -> Vec<String> {
        let outs = self.mapper.on_worker_text(text);
        let mut worker = Vec::new();
        self.run(outs, &mut worker);
        worker
    }

    /// Carries out the mapper's asks depth first, so every frame leaves in the order the callbacks produced it.
    fn run(&mut self, outs: Vec<Out>, worker: &mut Vec<String>) {
        for out in outs {
            match out {
                Out::Worker(text) => worker.push(self.on_the_way_out(text)),
                Out::UpstreamAudio(f32le) => {
                    let samples: Vec<f32> = f32le
                        .chunks_exact(4)
                        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                        .collect();
                    let mut events = Vec::new();
                    let fed = self.stream.feed(&samples, &mut events);
                    self.deliver(events, worker);
                    if let Err(error) = fed {
                        worker.push(engine_error(&error));
                    }
                }
                Out::UpstreamText(control) => self.control(&control, worker),
            }
        }
    }

    /// The mapper's control for mynah, done in process as the server did it.
    fn control(&mut self, control: &str, worker: &mut Vec<String>) {
        let kind = serde_json::from_str::<Value>(control)
            .ok()
            .and_then(|value| value.get("type").and_then(Value::as_str).map(str::to_owned));
        match kind.as_deref() {
            Some("finalize") => {
                let mut events = Vec::new();
                let finished = self.stream.finish(&mut events);
                self.deliver(events, worker);
                if let Err(error) = finished {
                    worker.push(engine_error(&error));
                }
                // The server's `done` follows the flush whether or not it worked, and its stream starts again.
                let outs = self.mapper.on_upstream_text(r#"{"type":"done"}"#);
                self.run(outs, worker);
                self.reset(worker);
            }
            Some("reset") => self.reset(worker),
            _ => {}
        }
    }

    fn reset(&mut self, worker: &mut Vec<String>) {
        if let Err(error) = self.stream.reset() {
            worker.push(engine_error(&error));
        }
    }

    /// Each callback, as the v2 frame the server would have written for it, into the mapper, in order.
    fn deliver(&mut self, events: Vec<Event>, worker: &mut Vec<String>) {
        let finite = |v: f64| if v.is_finite() { v } else { 0.0 };
        for event in events {
            let frame = match event {
                Event::Delta { text, t0, t1 } => {
                    json!({ "type": "delta", "text": text, "final": true, "t0": finite(t0), "t1": finite(t1) })
                }
                Event::Eou { t } => json!({ "type": "eou", "t": finite(t) }),
            };
            let outs = self.mapper.on_upstream_text(&frame.to_string());
            self.run(outs, worker);
        }
    }

    /// A worker frame on its way to the gateway: a `final` gets the numbers pass.
    fn on_the_way_out(&self, text: String) -> String {
        if self.numbers == Numbers::Spoken {
            return text;
        }
        let Ok(frame) = serde_json::from_str::<Value>(&text) else {
            return text;
        };
        let utterance_id = frame
            .get("utteranceId")
            .and_then(Value::as_u64)
            .and_then(|id| u32::try_from(id).ok());
        match (
            frame.get("type").and_then(Value::as_str),
            frame.get("text").and_then(Value::as_str),
            utterance_id,
        ) {
            (Some("final"), Some(words), Some(utterance_id)) => {
                wire::final_text(&itn::digits(words), utterance_id)
            }
            _ => text,
        }
    }
}

/// A recognizer failure as one error frame, scoped to no utterance.
fn engine_error(error: &EngineError) -> String {
    wire::error(&format!("mynah-asr: {error}"), None)
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;

    use super::*;

    /// A recorded mynah stream: each `feed` returns the next scripted callbacks, `finish` the next scripted tail.
    #[derive(Debug, Default)]
    struct Recorded {
        feeds: VecDeque<Vec<Event>>,
        tails: VecDeque<Vec<Event>>,
        calls: Vec<String>,
        fed_samples: usize,
        fail_feed: bool,
    }

    impl Stream for Recorded {
        fn feed(&mut self, samples: &[f32], events: &mut Vec<Event>) -> Result<(), EngineError> {
            self.calls.push("feed".to_string());
            self.fed_samples += samples.len();
            if self.fail_feed {
                return Err(EngineError { call: "feed" });
            }
            events.extend(self.feeds.pop_front().unwrap_or_default());
            Ok(())
        }

        fn finish(&mut self, events: &mut Vec<Event>) -> Result<(), EngineError> {
            self.calls.push("finish".to_string());
            events.extend(self.tails.pop_front().unwrap_or_default());
            Ok(())
        }

        fn reset(&mut self) -> Result<(), EngineError> {
            self.calls.push("reset".to_string());
            Ok(())
        }
    }

    fn delta(text: &str, t0: f64, t1: f64) -> Event {
        Event::Delta {
            text: text.to_string(),
            t0,
            t1,
        }
    }

    /// 80 ms of 24 kHz silence, as the gateway sends it.
    fn frame() -> Vec<u8> {
        vec![0u8; 1920 * 4]
    }

    fn adapter(feeds: Vec<Vec<Event>>, tails: Vec<Vec<Event>>) -> Adapter<Recorded> {
        Adapter::new(
            Recorded {
                feeds: feeds.into(),
                tails: tails.into(),
                ..Recorded::default()
            },
            AdapterConfig {
                mapper: MapperConfig {
                    text_gap_ms: 0,
                    max_utterance_ms: 0,
                },
                numbers: Numbers::Digits,
            },
        )
    }

    /// A recorded sequence of mynah result
    /// callbacks (partial deltas, an `is_eou` with empty text, then the `finish` text) maps to speech start, the
    /// running interims, speech end at the endpoint, one final, and utterance ids that count up.
    #[test]
    fn callback_sequence_maps_to_worker_frames() {
        let mut adapter = adapter(
            vec![
                vec![delta("Turn on", 0.0, 0.32)],
                vec![delta(" the kitchen", 0.32, 0.64)],
                vec![Event::Eou { t: 0.9 }],
                vec![delta("Stop", 0.0, 0.32)],
                vec![Event::Eou { t: 0.5 }],
            ],
            vec![
                vec![delta(" lights.", 0.64, 1.1)],
                vec![delta(".", 0.32, 0.6)],
            ],
        );
        let mut frames = Vec::new();
        for _ in 0..5 {
            frames.extend(adapter.on_worker_audio(&frame()));
        }
        let want = vec![
            wire::status("speech start", 1),
            wire::interim("Turn on", 1),
            wire::interim("Turn on the kitchen", 1),
            wire::status("speech end", 1),
            wire::final_text("Turn on the kitchen lights.", 1),
            wire::status("speech start", 2),
            wire::interim("Stop", 2),
            wire::status("speech end", 2),
            wire::final_text("Stop.", 2),
        ];
        assert_eq!(frames, want);
        let stream = adapter.stream_mut();
        assert_eq!(
            stream.calls,
            ["feed", "feed", "feed", "finish", "reset", "feed", "feed", "finish", "reset"]
        );
        assert!(
            stream.fed_samples > 0,
            "the resampled audio reached the stream"
        );
    }

    /// The gateway's `stop` resets the stream; the old utterance's late callbacks are dropped until the fresh
    /// stream's first delta (its `t0` is 0), which opens the next utterance.
    #[test]
    fn stop_resets_the_stream_and_drops_the_old_utterance() {
        let mut adapter = adapter(
            vec![
                vec![delta("half a", 0.0, 0.32)],
                vec![delta(" sentence", 0.32, 0.64), Event::Eou { t: 0.7 }],
                vec![delta("next", 0.0, 0.32)],
            ],
            vec![],
        );
        let mut frames = adapter.on_worker_audio(&frame());
        frames.extend(adapter.on_worker_text(r#"{"type":"stop"}"#));
        frames.extend(adapter.on_worker_audio(&frame()));
        frames.extend(adapter.on_worker_audio(&frame()));
        assert_eq!(
            frames,
            vec![
                wire::status("speech start", 1),
                wire::interim("half a", 1),
                wire::status("speech start", 2),
                wire::interim("next", 2),
            ]
        );
        assert_eq!(
            adapter.stream_mut().calls,
            ["feed", "reset", "feed", "feed"]
        );
    }

    /// A final's spelled-out numbers reach the wire as digits; the interims keep the model's words.
    #[test]
    fn a_final_goes_through_the_numbers_pass() {
        let mut adapter = adapter(
            vec![
                vec![delta("Set a timer for ten minutes", 0.0, 0.64)],
                vec![Event::Eou { t: 0.9 }],
            ],
            vec![vec![delta(".", 0.64, 1.0)]],
        );
        let mut frames = adapter.on_worker_audio(&frame());
        frames.extend(adapter.on_worker_audio(&frame()));
        assert_eq!(
            frames,
            vec![
                wire::status("speech start", 1),
                wire::interim("Set a timer for ten minutes", 1),
                wire::status("speech end", 1),
                wire::final_text("Set a timer for 10 minutes.", 1),
            ]
        );
    }

    /// With the numbers pass off, the final is the model's words.
    #[test]
    fn spoken_numbers_leave_the_final_alone() {
        let mut adapter = Adapter::new(
            Recorded {
                feeds: vec![
                    vec![delta("ten minutes", 0.0, 0.3)],
                    vec![Event::Eou { t: 0.5 }],
                ]
                .into(),
                ..Recorded::default()
            },
            AdapterConfig {
                mapper: MapperConfig {
                    text_gap_ms: 0,
                    max_utterance_ms: 0,
                },
                numbers: Numbers::Spoken,
            },
        );
        let mut frames = adapter.on_worker_audio(&frame());
        frames.extend(adapter.on_worker_audio(&frame()));
        assert_eq!(frames.last(), Some(&wire::final_text("ten minutes", 1)));
    }

    /// A recognizer failure is one error frame on the worker wire, scoped to no utterance; the connection goes on.
    #[test]
    fn an_engine_failure_is_an_error_frame() {
        let mut adapter = adapter(vec![], vec![]);
        adapter.stream_mut().fail_feed = true;
        let frames = adapter.on_worker_audio(&frame());
        let value: Value = serde_json::from_str(&frames[0]).unwrap();
        assert_eq!(value["type"], json!("error"));
        assert!(value.get("utteranceId").is_none(), "{value}");
        assert!(
            value["message"]
                .as_str()
                .unwrap()
                .contains("mynah_asr_stream_feed"),
            "{value}"
        );
    }

    /// `getstatus` is answered without touching the stream.
    #[test]
    fn getstatus_is_answered_by_the_mapper() {
        let mut adapter = adapter(vec![], vec![]);
        let frames = adapter.on_worker_text(r#"{"type":"getstatus"}"#);
        assert_eq!(frames, vec![wire::ready(mynah_stt_shim::mapper::READY)]);
        assert!(adapter.stream_mut().calls.is_empty());
    }
}
