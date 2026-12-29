//! `vulpine-realtime-stt`: the gateway's STT worker wire in front of an OpenAI Realtime transcription server.
//!
//! For example in front of
//! `speech serve parakeet-tdt-0.6b-v3 silero-vad`:
//!
//! ```text
//! vulpine-realtime-stt --upstream ws://127.0.0.1:8080/v1/realtime
//! ```

use std::net::SocketAddr;

use anyhow::{bail, Context as _, Result};
use clap::Parser;
use realtime_stt_shim::{
    mapper::SessionConfig,
    serve::{serve, ShimConfig},
};
use tokio::net::TcpListener;

/// Bridges the gateway's STT worker wire to an OpenAI Realtime transcription server.
#[derive(Debug, Parser)]
#[command(name = "vulpine-realtime-stt", version)]
struct Args {
    /// Where the gateway dials: the hardpoint's endpoint, a loopback address.
    #[arg(long, default_value = "127.0.0.1:10230")]
    listen: SocketAddr,
    /// The Realtime server's WebSocket on loopback, such as ws://127.0.0.1:8080/v1/realtime (paddock adds
    /// ?intent=transcription, mlx-audio ?model=<id>).
    #[arg(long)]
    upstream: String,
    /// The language the session transcribes; empty leaves it to the model.
    #[arg(long, default_value = "en")]
    language: String,
    /// The server's transcription model id (LocalAI: its pipeline's name); the one it holds when left out.
    #[arg(long)]
    model: Option<String>,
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
        SessionConfig {
            language: Some(args.language),
            model: args.model,
        },
    )?;
    config.worker_protocol = args.worker_protocol;
    let listener = TcpListener::bind(args.listen)
        .await
        .with_context(|| format!("listen on {}", args.listen))?;
    eprintln!(
        "vulpine-realtime-stt: worker wire on ws://{} -> {}",
        args.listen,
        stt_shim_wire::wire::redact_url(&config.upstream)
    );
    serve(listener, config).await
}
