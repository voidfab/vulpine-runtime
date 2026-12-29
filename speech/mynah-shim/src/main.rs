//! `vulpine-mynah-stt`: the gateway's STT worker wire in front of mynah-asr's streaming WebSocket.
//!
//! In front of
//! `mynah-asr-server -m models/nemotron-3.5-asr-streaming-0.6b --quant int8 -p 8090`:
//!
//! ```text
//! vulpine-mynah-stt --upstream ws://127.0.0.1:8090/v1/audio/stream --language en-US
//! ```

use std::net::SocketAddr;

use anyhow::{bail, Context as _, Result};
use clap::Parser;
use mynah_stt_shim::{
    mapper::{MapperConfig, DEFAULT_TEXT_GAP_MS},
    serve::{serve, ShimConfig},
};
use tokio::net::TcpListener;

/// Bridges the gateway's STT worker wire to mynah-asr's streaming WebSocket.
#[derive(Debug, Parser)]
#[command(name = "vulpine-mynah-stt", version)]
struct Args {
    /// Where the gateway dials: the hardpoint's endpoint, a loopback address.
    #[arg(long, default_value = "127.0.0.1:10231")]
    listen: SocketAddr,
    /// mynah's stream on loopback, such as ws://127.0.0.1:8090/v1/audio/stream (it may add model= or lookahead=).
    #[arg(long)]
    upstream: String,
    /// The locale mynah transcribes (Nemotron's tags: en-US, de-DE, ...; auto detects); empty leaves mynah's default.
    #[arg(long, default_value = "en-US")]
    language: String,
    /// Audio with no new text, in ms, that ends an utterance when mynah sends no `eou` (its server attaches no VAD);
    /// 0 waits for `eou` only.
    #[arg(long, default_value_t = DEFAULT_TEXT_GAP_MS)]
    text_gap_ms: u32,
    /// Speak the wire crate's typed binary frames (a version handshake, and markers that are echoed back; its
    /// `worker_protocol` module) with a client that offers them on its upgrade (`x-vulpine-worker-protocol`). A client
    /// that offers nothing gets the plain wire.
    #[arg(long)]
    worker_protocol: bool,
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    if !args.listen.ip().is_loopback() {
        bail!(
            "--listen {} is not loopback: the gateway's stt hardpoint dials loopback only",
            args.listen
        );
    }
    let mut config = ShimConfig::new(
        &args.upstream,
        &args.language,
        MapperConfig {
            text_gap_ms: args.text_gap_ms,
            max_utterance_ms: 0,
        },
    )?;
    config.worker_protocol = args.worker_protocol;
    let listener = TcpListener::bind(args.listen)
        .await
        .with_context(|| format!("listen on {}", args.listen))?;
    eprintln!(
        "vulpine-mynah-stt: worker wire on ws://{} -> {}",
        args.listen,
        stt_shim_wire::wire::redact_url(&config.upstream)
    );
    serve(listener, config).await
}
