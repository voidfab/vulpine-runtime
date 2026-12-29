//! The STT worker wire in front of mynah-asr's streaming WebSocket, protocol v2.
//!
//! mynah-asr (MIT, C11) streams Nemotron 3.5 on Linux and macOS, on the CPU, Metal or CUDA, behind
//! `GET /v1/audio/stream`. This crate is one shim from that stream to the wire Vulpine's voice gateway dials:
//!
//! - [`mapper`] turns each frame of either side into frames for the other, with no I/O;
//! - [`serve`] listens on loopback for the gateway and opens one mynah stream per connection.

pub mod mapper;
pub mod serve;
