//! The mapper on mynah-asr v2 frames. `cargo test -p vulpine-mynah-stt-shim mynah_frames`.
//!
//! Each fixture under tests/fixtures/ is mynah's side of one stream, one JSON frame per line, written from a static read
//! of its source (`server/sched.c` builds `delta`, `eou`, `done` and `error`; its `server.md` documents them). The frame types, field names, field order and
//! the v1 alias fields are mynah's; the times and words are made up. A line `{"worker": {...}}` is a text frame from the
//! gateway at that point, and `{"worker_audio_ms": N}` is N ms of 24 kHz silence from the gateway.

use mynah_stt_shim::mapper::{Mapper, MapperConfig, Out, DEFAULT_TEXT_GAP_MS};
use serde_json::{json, Value};

/// What a replay sent each way.
#[derive(Debug, Default)]
struct Replay {
    worker: Vec<Value>,
    upstream: Vec<Value>,
    upstream_audio_bytes: usize,
}

/// Replays a fixture through a fresh mapper with the default text gap.
fn replay(fixture: &str) -> Replay {
    replay_with(fixture, MapperConfig::default())
}

fn replay_with(fixture: &str, config: MapperConfig) -> Replay {
    let mut mapper = Mapper::new(config);
    let mut replay = Replay::default();
    for line in fixture.lines().filter(|line| !line.trim().is_empty()) {
        let value: Value = serde_json::from_str(line).expect("fixture line is JSON");
        let outs = if let Some(frame) = value.get("worker") {
            mapper.on_worker_text(&frame.to_string())
        } else if let Some(ms) = value.get("worker_audio_ms").and_then(Value::as_u64) {
            mapper.on_worker_audio(&silence_24k(ms))
        } else {
            mapper.on_upstream_text(line)
        };
        for out in outs {
            match out {
                Out::Worker(text) => replay.worker.push(serde_json::from_str(&text).unwrap()),
                Out::UpstreamText(text) => {
                    replay.upstream.push(serde_json::from_str(&text).unwrap())
                }
                Out::UpstreamAudio(bytes) => replay.upstream_audio_bytes += bytes.len(),
            }
        }
    }
    replay
}

/// `ms` of f32le silence at 24 kHz, as the gateway sends it.
fn silence_24k(ms: u64) -> Vec<u8> {
    vec![0; usize::try_from(ms * 24 * 4).unwrap()]
}

fn start(id: u32) -> Value {
    json!({ "type": "status", "message": "speech start", "utteranceId": id })
}

fn end(id: u32) -> Value {
    json!({ "type": "status", "message": "speech end", "utteranceId": id })
}

fn interim(text: &str, id: u32) -> Value {
    json!({ "type": "interim", "text": text, "utteranceId": id })
}

fn final_(text: &str, id: u32) -> Value {
    json!({ "type": "final", "text": text, "utteranceId": id })
}

fn error(message: &str) -> Value {
    json!({ "type": "error", "message": message })
}

fn finalize() -> Value {
    json!({ "type": "finalize" })
}

fn reset() -> Value {
    json!({ "type": "reset" })
}

/// Deltas only add text, so `interim` carries the running text; the first delta opens the
/// utterance with a synthesized speech start; `eou` is speech end and asks mynah to `finalize`; the delta after the
/// endpoint (mynah: "the endpoint can arrive before the last words") joins the text; `done` sends the final. One
/// utteranceId throughout.
#[test]
fn mynah_frames_one_utterance() {
    let replay = replay(include_str!("fixtures/one_utterance.jsonl"));
    assert_eq!(
        replay.worker,
        [
            start(1),
            interim("Turn on", 1),
            interim("Turn on the kitchen", 1),
            end(1),
            final_("Turn on the kitchen lights.", 1),
        ]
    );
    assert_eq!(replay.upstream, [finalize()]);
}

/// After `done` mynah resets its stream for the next audio (its clock starts again at 0): the next delta opens the
/// next utterance under the next utteranceId.
#[test]
fn mynah_frames_two_utterances_on_one_stream() {
    let replay = replay(include_str!("fixtures/two_utterances.jsonl"));
    assert_eq!(
        replay.worker,
        [
            start(1),
            interim("Pause", 1),
            end(1),
            final_("Pause the music.", 1),
            start(2),
            interim("Thanks.", 2),
            end(2),
            final_("Thanks.", 2),
        ]
    );
    assert_eq!(replay.upstream, [finalize(), finalize()]);
}

/// mynah's server attaches no VAD, so as shipped it sends no `eou`: audio with no new text for the text gap ends the
/// utterance the same way (speech end, `finalize`), and the tail mynah flushes joins the final.
#[test]
fn mynah_frames_a_text_gap_ends_the_utterance_without_eou() {
    let replay = replay(include_str!("fixtures/text_gap_no_eou.jsonl"));
    assert_eq!(
        replay.worker,
        [
            start(1),
            interim("What's", 1),
            interim("What's the time", 1),
            end(1),
            final_("What's the time?", 1),
        ]
    );
    assert_eq!(replay.upstream, [finalize()]);
    // 1.3 s at 24 kHz is 1.3 s at 16 kHz: 20,800 f32le samples.
    assert_eq!(replay.upstream_audio_bytes, 20_800 * 4);
    assert_eq!(DEFAULT_TEXT_GAP_MS, 800);
}

/// With the text gap off, only `eou` ends an utterance: the same stream stays open past 900 ms of no text.
#[test]
fn mynah_frames_a_zero_text_gap_waits_for_eou() {
    let replay = replay_with(
        include_str!("fixtures/text_gap_no_eou.jsonl"),
        MapperConfig {
            text_gap_ms: 0,
            max_utterance_ms: 0,
        },
    );
    assert_eq!(
        replay.worker[..3],
        [
            start(1),
            interim("What's", 1),
            interim("What's the time", 1)
        ]
    );
    assert!(replay.upstream.is_empty(), "{:?}", replay.upstream);
    // mynah's own done (an audio_limit or a close) still settles the utterance.
    assert_eq!(
        replay.worker[3..],
        [
            interim("What's the time?", 1),
            final_("What's the time?", 1)
        ]
    );
}

/// Text that never stops, with no `eou` and no gap (a television), still gets its final at the longest utterance, and
/// what follows is the next utterance.
#[test]
fn mynah_frames_the_longest_utterance_is_ended() {
    let mut mapper = Mapper::new(MapperConfig {
        text_gap_ms: 0,
        max_utterance_ms: 1_000,
    });
    let mut worker = Vec::new();
    let mut upstream = Vec::new();
    // Before any text there is no utterance, so nothing counts toward its length.
    let mut frames = vec![mapper.on_worker_audio(&silence_24k(5_000))];
    for step in 0..12u32 {
        let t0 = f64::from(step % 6) * 0.2;
        frames.push(
            mapper.on_upstream_text(&json!({"type": "delta", "text": " on", "t0": t0}).to_string()),
        );
        let sent = mapper.on_worker_audio(&silence_24k(200));
        let ended = sent.iter().any(|out| matches!(out, Out::UpstreamText(_)));
        frames.push(sent);
        if ended {
            frames.push(mapper.on_upstream_text(r#"{"type":"done"}"#));
        }
    }
    for out in frames.into_iter().flatten() {
        match out {
            Out::Worker(text) => {
                let frame: Value = serde_json::from_str(&text).unwrap();
                if frame["type"] != "interim" {
                    worker.push(frame);
                }
            }
            Out::UpstreamText(text) => upstream.push(serde_json::from_str::<Value>(&text).unwrap()),
            Out::UpstreamAudio(_) => {}
        }
    }
    assert_eq!(
        worker,
        [
            start(1),
            end(1),
            final_("on on on on on", 1),
            start(2),
            end(2),
            final_("on on on on on", 2),
            start(3),
        ]
    );
    assert_eq!(upstream, [finalize(), finalize()]);
}

/// The gateway's `stop` is mynah's `reset`. A delta of the old stream still in flight (its window does not start at
/// 0: a reset stream's first delta always does) is dropped, and the reset stream's first delta opens the next
/// utterance. The dropped utterance gets no speech end and no final, as with the Parakeet worker.
#[test]
fn mynah_frames_stop_resets_and_drops_the_old_streams_deltas() {
    let replay = replay(include_str!("fixtures/stop_mid_utterance.jsonl"));
    assert_eq!(
        replay.worker,
        [
            start(1),
            interim("Play", 1),
            start(2),
            interim("Stop.", 2),
            end(2),
            final_("Stop.", 2),
        ]
    );
    assert_eq!(replay.upstream, [reset(), finalize()]);
}

/// A `stop` while mynah finalizes: the tail's deltas and its `done` arrive after the reset and are dropped, so the
/// stopped utterance never reaches a final.
#[test]
fn mynah_frames_stop_while_finalizing_drops_the_tail_and_done() {
    let replay = replay(include_str!("fixtures/stop_while_finalizing.jsonl"));
    assert_eq!(
        replay.worker,
        [
            start(1),
            interim("Lights", 1),
            end(1),
            start(2),
            interim("Never mind", 2),
        ]
    );
    assert_eq!(replay.upstream, [finalize(), reset()]);
}

/// `getstatus` is answered by the shim (no speech words, so the gateway reads no VAD event); `setlanguage` and other
/// controls change nothing (the locale is the shim's `--language`, sent at connect); an `eou` with no text heard opens
/// nothing; mynah's errors are one bounded line; an `audio_limit` is followed by mynah's own `done`, which settles the
/// open utterance.
#[test]
fn mynah_frames_controls_and_errors() {
    let replay = replay(include_str!("fixtures/controls_and_errors.jsonl"));
    assert_eq!(
        replay.worker,
        [
            json!({ "type": "status", "message": "mynah stream ready" }),
            error(
                r#"mynah-asr: unknown_control: expected {"type":"finalize"} or {"type":"reset"}"#
            ),
            start(1),
            interim("Hello", 1),
            error("mynah-asr: audio_limit: the stream reached --max-audio-seconds"),
            final_("Hello", 1),
        ]
    );
    assert!(replay.upstream.is_empty(), "{:?}", replay.upstream);
}

fn flushed() -> Value {
    json!({ "type": "flushed" })
}

/// The gateway's `flush` ends the open utterance as an `eou` would (speech end,
/// `finalize`), and the shim answers `flushed` after the final mynah's `done` joins, so the gateway settles the press
/// without its 2.5 s of quiet.
#[test]
fn mynah_frames_flush_finalizes_the_open_utterance_and_answers_after_its_final() {
    let replay = replay(include_str!("fixtures/flush_open.jsonl"));
    assert_eq!(
        replay.worker,
        [
            start(1),
            interim("Turn on", 1),
            end(1),
            final_("Turn on lights.", 1),
            flushed(),
        ]
    );
    assert_eq!(replay.upstream, [finalize()]);
}

/// A `flush` that finds the utterance already finalizing (an `eou` came first) asks mynah for nothing more and
/// still answers after the final.
#[test]
fn mynah_frames_flush_while_finalizing_waits_for_done() {
    let replay = replay(include_str!("fixtures/flush_while_finalizing.jsonl"));
    assert_eq!(
        replay.worker,
        [
            start(1),
            interim("Pause the", 1),
            end(1),
            final_("Pause the music.", 1),
            flushed(),
        ]
    );
    assert_eq!(replay.upstream, [finalize()]);
}

/// With no utterance open there is nothing to wait for: `flushed` at once, and nothing goes upstream. A `stop` ends
/// whatever was open, so a flush after it is the same.
#[test]
fn mynah_frames_flush_with_nothing_open_answers_at_once() {
    let replay = replay(include_str!("fixtures/flush_nothing_open.jsonl"));
    assert_eq!(
        replay.worker,
        [flushed(), start(1), interim("Hello", 1), flushed()]
    );
    assert_eq!(replay.upstream, [reset()]);
}

/// A `stop` after a `flush` resets the stream: the old stream's tail and `done` are dropped and no `flushed` follows
/// them (the request the flush was for is gone).
#[test]
fn mynah_frames_stop_after_flush_drops_the_answer() {
    let replay = replay(include_str!("fixtures/flush_then_stop.jsonl"));
    assert_eq!(replay.worker, [start(1), interim("Lights", 1), end(1)]);
    assert_eq!(replay.upstream, [finalize(), reset()]);
}

/// A frame from mynah that is not JSON is an error frame, not a dropped connection; nor is a control from the gateway.
#[test]
fn mynah_frames_not_json_is_an_error_frame() {
    let mut mapper = Mapper::default();
    assert_eq!(
        mapper.on_upstream_text("{not json"),
        [Out::Worker(
            json!({"type": "error", "message": "mynah-asr sent a frame that is not JSON"})
                .to_string()
        )]
    );
    assert_eq!(
        mapper.on_worker_text("stop"),
        [Out::Worker(
            json!({"type": "error", "message": "control frame is not JSON"}).to_string()
        )]
    );
}

/// The gateway's 24 kHz f32le becomes mynah's 16 kHz f32le, two samples for three, the filter carried across frames;
/// a frame that is not whole f32 samples is refused with an error frame and nothing goes upstream.
#[test]
fn mynah_frames_audio_goes_up_at_16_khz() {
    let mut mapper = Mapper::default();
    let Ok([Out::UpstreamAudio(first)]) =
        <[Out; 1]>::try_from(mapper.on_worker_audio(&silence_24k(20)))
    else {
        panic!("one 20 ms frame makes one upstream frame");
    };
    assert_eq!(first.len(), 320 * 4);
    let mut total = first.len();
    for _ in 0..49 {
        for out in mapper.on_worker_audio(&silence_24k(20)) {
            let Out::UpstreamAudio(bytes) = out else {
                panic!("silence with no utterance open sends only audio: {out:?}");
            };
            total += bytes.len();
        }
    }
    assert_eq!(total, 16_000 * 4, "one second in, one second out");
    assert_eq!(
        mapper.on_worker_audio(&[0, 0, 0]),
        [Out::Worker(
            json!({"type": "error", "message": "audio frame of 3 bytes is not f32le samples"})
                .to_string()
        )]
    );
    assert!(mapper.on_worker_audio(&[]).is_empty());
}
