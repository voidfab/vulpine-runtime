//! `vulpine-mynah-stt-helper`: the gateway's STT worker wire over mynah-asr's C library, in one process.
//!
//! It listens on the shim's port by default:
//!
//! ```text
//! vulpine-mynah-stt-helper --model models/nemotron-3.5-asr-streaming-0.6b --vad models/silero-vad
//! ```
//!
//! `itn` reads lines on stdin and writes each with its spelled-out numbers as digits, the pass every final takes.

use std::{
    io::{self, BufRead as _, Write as _},
    net::SocketAddr,
    path::PathBuf,
};

use anyhow::{bail, Context as _, Result};
use clap::{Parser, Subcommand, ValueEnum};
use mynah_stt_helper::{
    adapter::{AdapterConfig, Numbers},
    convert::{self, ConvertOptions},
    ffi::Quant,
    itn,
    serve::{require_dir, serve, Engine, EngineConfig},
    vad::{default_scratch, DEFAULT_MIN_SILENCE_MS},
};
use mynah_stt_shim::mapper::{MapperConfig, DEFAULT_TEXT_GAP_MS};
use tokio::net::TcpListener;

/// The longest utterance, in ms. mynah's own server caps the audio of a whole session (4 hours), then finalizes and
/// closes; the helper finalizes and goes on. A minute is twice the gateway's own longest utterance, so the gateway's
/// limit ends a spoken turn first and this one is for sound that never pauses.
const DEFAULT_MAX_UTTERANCE_MS: u32 = 60_000;

/// The STT worker wire over mynah-asr's streaming Nemotron, Silero in process.
#[derive(Debug, Parser)]
#[command(name = "vulpine-mynah-stt-helper", version)]
struct Args {
    #[command(subcommand)]
    command: Option<Command>,
    /// Where the gateway dials: the hardpoint's endpoint, a loopback address.
    #[arg(long, default_value = "127.0.0.1:10231")]
    listen: SocketAddr,
    /// The converted Nemotron pack (what `convert` writes).
    #[arg(long)]
    model: Option<PathBuf>,
    /// How the pack's large linears are held.
    #[arg(long, value_enum, default_value_t = QuantArg::Int8)]
    quant: QuantArg,
    /// Silero VAD v5, converted by mynah's convert_silero.py: utterances end at its endpoint. Without it, a text gap
    /// ends them.
    #[arg(long)]
    vad: Option<PathBuf>,
    /// Silero's minimum silence before an endpoint, in ms.
    #[arg(long, default_value_t = DEFAULT_MIN_SILENCE_MS)]
    vad_min_silence_ms: u32,
    /// Audio with no new text, in ms, that ends an utterance; 0 waits for Silero's endpoint only. Default: 0 with
    /// --vad, else 800.
    #[arg(long)]
    text_gap_ms: Option<u32>,
    /// The longest utterance, in ms of audio, before it is ended with a final and the next one begins; 0 sets no limit.
    #[arg(long, default_value_t = DEFAULT_MAX_UTTERANCE_MS)]
    max_utterance_ms: u32,
    /// The locale every stream transcribes (Nemotron's tags: en-US, de-DE, ...; auto detects).
    #[arg(long, default_value = "en-US")]
    language: String,
    /// The streaming lookahead preset; default the model's own.
    #[arg(long)]
    lookahead: Option<i32>,
    /// How many gateway connections at once (each one is a stream, about 13 MB).
    #[arg(long, default_value_t = 2)]
    max_streams: usize,
    /// How a final's numbers reach the wire: digits or the model's words.
    #[arg(long, value_enum, default_value_t = NumbersArg::Digits)]
    numbers: NumbersArg,
    /// Where the Silero overlay goes when --vad-min-silence-ms differs from the directory's own; default your cache
    /// folder. A folder that another user could write is refused.
    #[arg(long)]
    scratch: Option<PathBuf>,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Reads lines on stdin and writes each with its spelled-out numbers as digits.
    Itn,
    /// Converts a Hugging Face Nemotron directory into a mynah int8 pack with no Python.
    Convert(ConvertArgs),
}

#[derive(Debug, clap::Args)]
struct ConvertArgs {
    /// Directory containing Hugging Face Nemotron files (config.json, tokenizer.json, model.safetensors).
    input: PathBuf,
    /// Output pack directory; defaults to converting in place inside INPUT.
    #[arg(long)]
    output: Option<PathBuf>,
    /// Target weight quantization for the pack's large linears.
    #[arg(long, value_enum, default_value_t = QuantArg::Int8)]
    quant: QuantArg,
    /// Remove input model.safetensors after writing a quantized pack in place.
    #[arg(long)]
    delete_f32: bool,
    /// Fail unless the written weights file matches this 64-hex SHA-256 digest.
    #[arg(long)]
    verify_sha256: Option<String>,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum QuantArg {
    F32,
    Int8,
    Int4,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum NumbersArg {
    Digits,
    Spoken,
}

impl From<QuantArg> for Quant {
    fn from(value: QuantArg) -> Self {
        match value {
            QuantArg::F32 => Self::F32,
            QuantArg::Int8 => Self::Int8,
            QuantArg::Int4 => Self::Int4,
        }
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    match args.command {
        Some(Command::Itn) => run_itn(),
        Some(Command::Convert(convert_args)) => run_convert(convert_args),
        None => run_serve(args),
    }
}

fn run_convert(args: ConvertArgs) -> Result<()> {
    let output = args.output.unwrap_or_else(|| args.input.clone());
    let report = convert::convert_pack(&ConvertOptions {
        input_dir: args.input,
        output_dir: output,
        quant: args.quant.into(),
        delete_f32: args.delete_f32,
        verify_sha256: args.verify_sha256,
    })?;
    let line = serde_json::json!({
        "output_dir": report.output_dir.display().to_string(),
        "weights": report.weights_path.display().to_string(),
        "bytes": report.weights_bytes,
        "sha256": report.weights_sha256,
        "quantized_tensors": report.quantized_tensors,
        "passthrough_tensors": report.passthrough_tensors,
    });
    writeln!(io::stdout().lock(), "{line}").context("write stdout")?;
    Ok(())
}

fn run_itn() -> Result<()> {
    let stdout = io::stdout();
    let mut out = stdout.lock();
    for line in io::stdin().lock().lines() {
        let line = line.context("read stdin")?;
        writeln!(out, "{}", itn::digits(&line)).context("write stdout")?;
    }
    Ok(())
}

fn run_serve(args: Args) -> Result<()> {
    if !args.listen.ip().is_loopback() {
        bail!(
            "--listen {} is not loopback: the gateway's stt hardpoint dials loopback only",
            args.listen
        );
    }
    let Some(model_dir) = args.model else {
        bail!("--model <the converted Nemotron pack> is required to serve");
    };
    require_dir(&model_dir, "model directory")?;
    if let Some(vad) = &args.vad {
        require_dir(vad, "Silero directory")?;
    }
    let text_gap_ms = args.text_gap_ms.unwrap_or(if args.vad.is_some() {
        0
    } else {
        DEFAULT_TEXT_GAP_MS
    });
    let config = EngineConfig {
        model_dir,
        quant: args.quant.into(),
        vad_dir: args.vad,
        min_silence_ms: args.vad_min_silence_ms,
        scratch: args.scratch.unwrap_or_else(default_scratch),
        language: args.language,
        lookahead: args.lookahead,
        max_streams: args.max_streams.max(1),
        adapter: AdapterConfig {
            mapper: MapperConfig {
                text_gap_ms,
                max_utterance_ms: args.max_utterance_ms,
            },
            numbers: match args.numbers {
                NumbersArg::Digits => Numbers::Digits,
                NumbersArg::Spoken => Numbers::Spoken,
            },
        },
    };
    let (engine, ready) = Engine::start(config)?;
    let endpoint = match &ready.vad_dir {
        Some(dir) => format!(
            "Silero at {} ({} ms)",
            dir.display(),
            args.vad_min_silence_ms
        ),
        None => format!("no VAD, text gap {text_gap_ms} ms"),
    };
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .context("start the async runtime")?;
    runtime.block_on(async move {
        let listener = TcpListener::bind(args.listen)
            .await
            .with_context(|| format!("listen on {}", args.listen))?;
        eprintln!(
            "vulpine-mynah-stt-helper: mynah-asr {} in process; worker wire on ws://{}; {endpoint}",
            ready.version, args.listen
        );
        serve(listener, engine).await
    })
}
