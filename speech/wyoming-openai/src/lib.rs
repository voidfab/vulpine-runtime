//! A Wyoming TTS server in front of an OpenAI-speech server.
//!
//! Vulpine's voice gateway speaks Wyoming to its TTS server, and so do other assistants. Many TTS servers speak OpenAI's
//! `POST /v1/audio/speech` instead: [preowned](https://github.com/mattt/preowned) (macOS's system voices, one whole
//! buffer) and [qwentts.cpp](https://github.com/ServeurpersoCom/qwentts.cpp)'s `tts-server` (vulpine's own engine on
//! CUDA, Vulkan or the CPU, a chunked body while the model runs). This crate answers
//! `synthesize {text}` by asking such a server for raw PCM and re-framing the body as `audio-start`, one
//! `audio-chunk` per piece of body as it lands, and `audio-stop`:
//!
//! - [`config`] validates upstream route paths, accepted media types, and `[openai_speech]` hardpoint settings;
//! - [`wyoming`] reads and writes Wyoming events;
//! - [`http`] is the loopback HTTP/1.1 client, which hands back a chunked body one chunk at a time;
//! - [`pcm`] keeps every `audio-chunk` whole 16-bit samples when a body piece ends on an odd byte, and strips WAV headers;
//! - [`sentences`] splits multi-sentence replies into bounded chunks for whole-buffer pipelining;
//! - [`serve`] listens on loopback and renders one request at a time per connection, pipelining one sentence ahead.

pub mod config;
pub mod http;
pub mod pcm;
pub mod sentences;
pub mod serve;
pub mod wyoming;
