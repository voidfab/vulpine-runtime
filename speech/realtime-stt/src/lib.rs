//! The STT worker wire in front of an OpenAI Realtime transcription server.
//!
//! [speech.cpp](https://github.com/nyosegawa/speech.cpp), [LocalAI](https://github.com/mudler/LocalAI),
//! [paddock](https://github.com/truespar/paddock) and [mlx-audio](https://github.com/Neywa-Labs/mlx-audio) all speak the
//! Realtime transcription session over a WebSocket. This
//! crate is one shim from that session to the wire Vulpine's voice gateway dials:
//!
//! - [`mapper`] turns each frame of either side into frames for the other, with no I/O;
//! - [`serve`] listens on loopback for the gateway and opens one Realtime session per connection.

pub mod mapper;
pub mod serve;
