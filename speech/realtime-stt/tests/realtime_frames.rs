//! The mapper on event fixtures. `cargo test -p vulpine-realtime-stt-shim realtime_frames`.
//!
//! Each fixture under tests/fixtures/ is the server's side of one session, one JSON event per line, written from a
//! static read of the server's source: the
//! event names, field names and order are the server's; the ids, times and words are made up. A line
//! `{"worker": {...}}` is a text frame from the gateway at that point.

use realtime_stt_shim::mapper::{f32le_to_s16le, Mapper, Out, SessionConfig};
use serde_json::{json, Value};

/// Replays a fixture through a fresh mapper: the gateway's frames out, and the upstream frames the gateway's own
/// frames caused, in order.
fn replay(fixture: &str) -> (Vec<Value>, Vec<Value>) {
    let mut mapper = Mapper::default();
    let mut worker = Vec::new();
    let mut upstream = Vec::new();
    for line in fixture.lines().filter(|line| !line.trim().is_empty()) {
        let value: Value = serde_json::from_str(line).expect("fixture line is JSON");
        let outs = match value.get("worker") {
            Some(frame) => mapper.on_worker_text(&frame.to_string()),
            None => mapper.on_upstream_text(line),
        };
        for out in outs {
            match out {
                Out::Worker(text) => worker.push(serde_json::from_str(&text).unwrap()),
                Out::Upstream(text) => upstream.push(serde_json::from_str(&text).unwrap()),
            }
        }
    }
    (worker, upstream)
}

/// The one message of `outs`.
fn only(outs: Vec<Out>) -> Out {
    let [out]: [Out; 1] = outs.try_into().expect("exactly one message");
    out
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

fn clear() -> Value {
    json!({ "type": "input_audio_buffer.clear" })
}

/// speech.cpp (tools/common/realtime-events.cpp, utterances.h): started, deltas that only add, stopped, committed,
/// the rest of the text as one more delta, then the completion that replaces the deltas.
#[test]
fn realtime_frames_speech_cpp_one_utterance() {
    let (worker, upstream) = replay(include_str!("fixtures/speech_cpp_utterance.jsonl"));
    assert_eq!(
        worker,
        [
            start(1),
            interim("Turn on", 1),
            interim("Turn on the kitchen", 1),
            end(1),
            final_("Turn on the kitchen lights.", 1),
        ]
    );
    assert!(upstream.is_empty());
}

/// speech.cpp completes an utterance after the next one has begun ("with the next utterance's events begun
/// meanwhile"): each item keeps its own utteranceId.
#[test]
fn realtime_frames_speech_cpp_completion_after_the_next_start() {
    let (worker, _) = replay(include_str!("fixtures/speech_cpp_interleaved.jsonl"));
    assert_eq!(
        worker,
        [
            start(1),
            interim("Pause", 1),
            end(1),
            start(2),
            final_("Pause.", 1),
            interim("the music", 2),
            end(2),
            final_("The music.", 2),
        ]
    );
}

/// A delta before its item's speech_started opens the utterance (a speech start is synthesized at once), and
/// the speech_started that follows opens nothing more.
#[test]
fn realtime_frames_a_delta_before_speech_started_opens_the_utterance_once() {
    let (worker, _) = replay(include_str!("fixtures/delta_before_speech_started.jsonl"));
    assert_eq!(
        worker,
        [
            start(1),
            interim("What's", 1),
            interim("What's the time", 1),
            end(1),
            final_("What's the time?", 1),
        ]
    );
}

/// `stop` is `input_audio_buffer.clear`; a committed item still completes after the clear (speech.cpp's
/// Assembly::clear drops only the buffer and the utterance under way), and that completion is dropped, as is a late
/// delta of the utterance the clear cut. The next utterance opens normally.
#[test]
fn realtime_frames_a_completion_after_clear_is_dropped() {
    let (worker, upstream) = replay(include_str!("fixtures/completed_after_clear.jsonl"));
    assert_eq!(
        worker,
        [
            start(1),
            interim("Never mind", 1),
            end(1),
            start(2),
            interim("Stop", 2),
            start(3),
            end(3),
            final_("Thanks.", 3),
        ]
    );
    assert_eq!(upstream, [clear(), clear()]);
}

/// LocalAI (core/http/endpoints/openai/realtime_turncoord.go): speech_started and speech_stopped carry an empty
/// item_id, `committed` is the first event to name the item, deltas come only after the commit, an empty transcript
/// still completes, and a clear does not stop a commit already made.
#[test]
fn realtime_frames_localai_names_its_item_at_the_commit() {
    let (worker, upstream) = replay(include_str!("fixtures/localai_server_vad.jsonl"));
    assert_eq!(
        worker,
        [
            start(1),
            end(1),
            final_("Is the front door locked?", 1),
            start(2),
            end(2),
            start(3),
            error("realtime server: not_implemented: input_audio_buffer.commit in conjunction with VAD"),
        ]
    );
    assert_eq!(upstream, [clear()]);
}

/// paddock (crates/paddock-runner/src/realtime.rs): live LocalAgreement deltas with a leading space after the first,
/// the remaining words as a last delta, and an item id renewed only after the completion, so the next utterance can
/// start under the same id; its error has a type and a message, no code.
#[test]
fn realtime_frames_paddock_reuses_an_item_for_the_next_utterance() {
    let (worker, _) = replay(include_str!("fixtures/paddock_live_deltas.jsonl"));
    assert_eq!(
        worker,
        [
            start(1),
            interim("Set a", 1),
            interim("Set a timer", 1),
            end(1),
            start(2),
            final_("Set a timer for ten minutes", 1),
            interim("Thanks", 2),
            error("realtime server: unknown event type"),
        ]
    );
}

/// mlx-audio (mlx_audio/server.py): conversation.item.added names the item under `item`, not `item_id`; deltas after
/// the commit; its error carries a message alone.
#[test]
fn realtime_frames_mlx_audio_one_turn() {
    let (worker, _) = replay(include_str!("fixtures/mlx_audio_turn.jsonl"));
    assert_eq!(
        worker,
        [
            start(1),
            interim("How warm", 1),
            end(1),
            final_("How warm is it outside?", 1),
            error("realtime server: invalid JSON"),
        ]
    );
}

/// The gateway's f32le (s16 / 32768) goes back to the same s16 samples, base64 in one append; out-of-range
/// samples clamp; a torn frame is an error, not an append.
#[test]
fn realtime_frames_audio_round_trips_to_s16() {
    let samples: [i16; 5] = [0, 1, -1, i16::MAX, i16::MIN];
    let f32le: Vec<u8> = samples
        .iter()
        .flat_map(|s| (f32::from(*s) / 32_768.0).to_le_bytes())
        .collect();
    let s16: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
    assert_eq!(f32le_to_s16le(&f32le), s16);
    let loud: Vec<u8> = [2.0_f32, -2.0, f32::NAN]
        .iter()
        .flat_map(|s| s.to_le_bytes())
        .collect();
    let clamped: Vec<u8> = [i16::MAX, i16::MIN, 0]
        .iter()
        .flat_map(|s| s.to_le_bytes())
        .collect();
    assert_eq!(f32le_to_s16le(&loud), clamped);

    let mut mapper = Mapper::default();
    let Out::Upstream(append) = only(mapper.on_worker_audio(&f32le)) else {
        panic!("an append");
    };
    let append: Value = serde_json::from_str(&append).unwrap();
    assert_eq!(append["type"], "input_audio_buffer.append");
    assert_eq!(append["audio"], "AAABAP///38AgA==");
    let Out::Worker(torn) = only(mapper.on_worker_audio(&[0, 0, 0])) else {
        panic!("an error");
    };
    assert!(torn.contains("\"type\":\"error\""), "{torn}");
}

/// The opening session.update is the GA transcription shape all four servers read, with server_vad's silence given
/// (LocalAI reads a missing one as 0); setlanguage re-sends it only when the language changes; getstatus answers a
/// status the gateway reads as neither speech start nor end.
#[test]
fn realtime_frames_session_update_and_control_frames() {
    let mut mapper = Mapper::new(SessionConfig {
        language: Some("en".to_string()),
        model: Some("voice-pipeline".to_string()),
    });
    let update: Value = serde_json::from_str(&mapper.session_update()).unwrap();
    assert_eq!(
        update,
        json!({
            "type": "session.update",
            "session": {
                "type": "transcription",
                "audio": { "input": {
                    "format": { "type": "audio/pcm", "rate": 24000 },
                    "transcription": { "model": "voice-pipeline", "language": "en" },
                    "turn_detection": { "type": "server_vad", "silence_duration_ms": 500 },
                } },
            },
        })
    );
    assert!(mapper
        .on_worker_text(r#"{"type":"setlanguage","lang":"en"}"#)
        .is_empty());
    let Out::Upstream(german) =
        only(mapper.on_worker_text(r#"{"type":"setlanguage","lang":"de"}"#))
    else {
        panic!("a session.update");
    };
    assert!(german.contains("\"language\":\"de\""), "{german}");
    let Out::Worker(status) = only(mapper.on_worker_text(r#"{"type":"getstatus"}"#)) else {
        panic!("a status");
    };
    let status: Value = serde_json::from_str(&status).unwrap();
    assert_eq!(status["type"], "status");
    let words = status["message"].as_str().unwrap();
    assert!(!words.contains("speech"), "{words}");
    assert!(mapper.on_worker_text(r#"{"type":"ping"}"#).is_empty());
}

fn flushed() -> Value {
    json!({ "type": "flushed" })
}

fn commit() -> Value {
    json!({ "type": "input_audio_buffer.commit" })
}

/// The gateway's `flush` is `input_audio_buffer.commit`; the item the commit names
/// completes, its final goes out, and `flushed` follows the final, so the gateway settles the press without its 2.5 s
/// of quiet.
#[test]
fn realtime_frames_flush_commits_and_answers_after_the_final() {
    let (worker, upstream) = replay(include_str!("fixtures/flush_open.jsonl"));
    assert_eq!(
        worker,
        [
            start(1),
            interim("Turn on", 1),
            end(1),
            final_("Turn on the lights.", 1),
            flushed(),
        ]
    );
    assert_eq!(upstream, [commit()]);
}

/// The server's VAD had already stopped and committed the item: the manual commit finds an empty buffer (an
/// `input_audio_buffer_commit_empty` error, not the gateway's to hear), and `flushed` waits for the item's completion.
#[test]
fn realtime_frames_flush_after_the_vad_stopped_waits_for_the_completion() {
    let (worker, upstream) = replay(include_str!("fixtures/flush_after_vad_stop.jsonl"));
    assert_eq!(
        worker,
        [
            start(1),
            interim("Pause", 1),
            end(1),
            final_("Pause.", 1),
            flushed(),
        ]
    );
    assert_eq!(upstream, [commit()]);
}

/// Audio the server's VAD never called speech: the commit makes an item that completes with no words. The gateway
/// hears its speech start and end, no final, then `flushed`.
#[test]
fn realtime_frames_flush_of_unheard_audio_answers_after_the_empty_completion() {
    let (worker, upstream) = replay(include_str!("fixtures/flush_unheard_buffer.jsonl"));
    assert_eq!(worker, [start(1), end(1), flushed()]);
    assert_eq!(upstream, [commit()]);
}

/// Nothing in the server's buffer: `commit_empty` answers the flush at once. Any other error stays an error frame.
#[test]
fn realtime_frames_flush_of_an_empty_buffer_answers_at_once() {
    let (worker, upstream) = replay(include_str!("fixtures/flush_empty_buffer.jsonl"));
    assert_eq!(
        worker,
        [flushed(), error("realtime server: overloaded: busy")]
    );
    assert_eq!(upstream, [commit()]);
}

/// A `stop` after a `flush` clears the buffer and retires the item: its late commit and completion are dropped and
/// no `flushed` follows (the request the flush was for is gone).
#[test]
fn realtime_frames_stop_after_flush_drops_the_answer() {
    let (worker, upstream) = replay(include_str!("fixtures/flush_then_stop.jsonl"));
    assert_eq!(worker, [start(1), interim("Lights", 1)]);
    assert_eq!(upstream, [commit(), clear()]);
}
