//! `vulpine-mynah-stt-helper`: the STT worker wire over mynah-asr's C library, in one process.
//!
//! Speech to text without an Apple Neural Engine. It replaces two processes (`mynah-asr-server` and the
//! `vulpine-mynah-stt` shim) with one, and drops the WebSocket hop
//! between them:
//!
//! - [`engine`] is what the helper needs from a streaming recognizer, as values;
//! - [`adapter`] bridges one worker connection to one stream through the shim's own mapper, with no I/O;
//! - [`itn`] writes a final's spelled-out numbers as digits;
//! - [`ffi`] is mynah's C API (vendored, built by build.rs) behind a safe model and stream;
//! - [`vad`] gives Silero the helper's minimum silence;
//! - [`serve`] is the loopback WebSocket the gateway dials and the one engine thread that owns the model.

pub mod adapter;
pub mod convert;
pub mod engine;
pub mod ffi;
pub mod itn;
pub mod serve;
pub mod vad;
