//! `vulpine-openai-speech`: a Wyoming TTS server in front of an OpenAI-speech server on loopback.
//!
//! For example in front of preowned's system voices or qwentts.cpp's `tts-server`:
//!
//! ```text
//! vulpine-openai-speech --upstream http://127.0.0.1:8027 --voice alloy
//! vulpine-openai-speech --listen 127.0.0.1:10241 --upstream http://127.0.0.1:8080
//! ```

use std::{net::SocketAddr, path::PathBuf, sync::Arc};

use anyhow::{bail, Context as _, Result};
use clap::Parser;
use openai_speech_shim::{
    config::{load_hardpoint_file, resolve_settings},
    http::Upstream,
    serve::{serve, ShimConfig},
};
use tokio::net::TcpListener;

/// Speaks Wyoming to the client and OpenAI speech to the server behind it.
#[derive(Debug, Parser)]
#[command(name = "vulpine-openai-speech", version)]
struct Args {
    /// Where the gateway dials: the hardpoint's endpoint, a loopback address.
    #[arg(long, default_value = "127.0.0.1:10240")]
    listen: SocketAddr,
    /// The speech server's base url on loopback, such as http://127.0.0.1:8027 (preowned) or http://127.0.0.1:8080
    /// (qwentts.cpp's tts-server); the shim POSTs `--upstream-path` (default `/v1/audio/speech`) under it.
    #[arg(long)]
    upstream: String,
    /// Optional `hardpoint.toml` manifest supplying `[openai_speech]` `upstream_path` and `accepted_media_types`.
    #[arg(long)]
    hardpoint: Option<PathBuf>,
    /// Upstream route path POSTed under `--upstream` (overrides `[openai_speech].upstream_path`; default `/v1/audio/speech`).
    #[arg(long)]
    upstream_path: Option<String>,
    /// Accepted response `Content-Type` media types (repeatable or comma-separated; overrides `[openai_speech].accepted_media_types`).
    #[arg(long = "accept-media", value_delimiter = ',')]
    accept_media: Option<Vec<String>>,
    /// The rate of the server's raw PCM in Hz (preowned and qwentts.cpp send 24000).
    #[arg(long, default_value_t = 24_000)]
    rate: u32,
    /// The voice asked for when the gateway names none (preowned needs one: an OpenAI name such as alloy, or an
    /// installed system voice; qwentts.cpp: a registered voice, else its default speaker).
    #[arg(long)]
    voice: Option<String>,
    /// The model id sent with each request, if the server wants one.
    #[arg(long)]
    model: Option<String>,
    /// The language sent with each request (qwentts.cpp reads it, such as English).
    #[arg(long)]
    language: Option<String>,
    /// The program name `describe` reports.
    #[arg(long, default_value = "openai-speech")]
    program: String,
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    if !args.listen.ip().is_loopback() {
        bail!(
            "--listen {} is not loopback: the gateway's tts hardpoint dials loopback only",
            args.listen
        );
    }
    if !(8_000..=192_000).contains(&args.rate) {
        bail!("--rate {} is not an audio rate in Hz", args.rate);
    }
    let hardpoint = args
        .hardpoint
        .as_deref()
        .map(load_hardpoint_file)
        .transpose()?;
    let (upstream_path, accepted_media_types) = resolve_settings(
        hardpoint.as_ref(),
        args.upstream_path.as_deref(),
        args.accept_media.as_deref(),
    )?;
    let config = ShimConfig {
        upstream: Upstream::parse(&args.upstream)?,
        upstream_path,
        accepted_media_types,
        rate: args.rate,
        voice: args.voice,
        model: args.model,
        language: args.language,
        program: args.program,
    };
    config.validate()?;
    let listener = TcpListener::bind(args.listen)
        .await
        .with_context(|| format!("listen on {}", args.listen))?;
    eprintln!(
        "vulpine-openai-speech: wyoming on tcp://{} -> {}{} (pcm at {} Hz)",
        args.listen,
        config.upstream.display(),
        config.upstream_path,
        config.rate
    );
    serve(listener, Arc::new(config)).await
}
