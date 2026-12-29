//! The carrier: the gateway's worker-wire WebSocket on loopback, and one engine thread that owns the model.
//!
//! mynah's streams are one-thread-at-a-time per model (mynah_asr.h), so one thread loads the model, opens every
//! stream and runs every adapter. Each connection is a task that forwards the gateway's frames
//! to that thread over a channel and writes back what the thread sends it. A stream opens before the gateway's
//! handshake is answered, so a helper at its stream cap refuses the handshake and the hardpoint's probe falls back to
//! its fallback, as the shim did when mynah's server was full.
//!
//! There are few streams, so who may hold one matters ([`stt_shim_wire::peer`]). The stream opens once the whole
//! upgrade request has been read and a web page's has been refused, so neither a page nor a client that never
//! finishes the handshake takes one. A connection that is quiet keeps its stream (the gateway holds the connection
//! while its microphone is closed); one that no longer answers a ping gives it back.
//!
//! A connection may have [`MAX_WAITING_BYTES`] of audio waiting for the engine. Past that its socket is not read until
//! the engine catches up, so a fast sender waits and nothing is dropped.

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{mpsc as std_mpsc, Arc},
    thread,
    time::Duration,
};

use anyhow::{anyhow, bail, Context as _, Result};
use futures_util::{SinkExt as _, StreamExt as _};
use stt_shim_wire::{
    carrier::{CLOSE_TIMEOUT, FRAME_WRITE_TIMEOUT},
    peer::{browser_refusal, refusal, ws_config, PeerCheck, PeerLimits, PeerWatch},
    wire,
};
use tokio::{
    net::{TcpListener, TcpStream},
    sync::{mpsc, OwnedSemaphorePermit, Semaphore},
    task::block_in_place,
    time::{sleep_until, timeout, Instant},
};
use tokio_tungstenite::{
    accept_hdr_async_with_config,
    tungstenite::{
        handshake::server::{ErrorResponse, Request, Response},
        http::StatusCode,
        Message,
    },
};

use crate::{
    adapter::{Adapter, AdapterConfig},
    ffi::{self, Model, MynahStream, Quant},
    vad,
};

/// How long the gateway's WebSocket handshake may take before the connection is dropped.
pub const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(3);

/// How much one connection may have waiting for the engine: two of the wire's largest frames, 87 s of audio.
pub const MAX_WAITING_BYTES: usize = 2 * wire::MAX_AUDIO_FRAME_BYTES;

/// What a waiting frame counts for at least, so that a flood of empty ones is bounded too.
const MIN_FRAME_COST: usize = 1024;

/// What one connection is held to.
#[derive(Debug, Clone, Copy)]
struct Limits {
    peer: PeerLimits,
    /// At least the largest frame the socket takes, or that frame would wait for ever.
    waiting_bytes: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            peer: PeerLimits::default(),
            waiting_bytes: MAX_WAITING_BYTES,
        }
    }
}

/// The helper's engine settings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineConfig {
    /// The converted Nemotron pack.
    pub model_dir: PathBuf,
    /// How the pack's linears are held.
    pub quant: Quant,
    /// Silero's converted directory; `None` runs with no VAD (the adapter's text gap ends utterances).
    pub vad_dir: Option<PathBuf>,
    /// Silero's minimum silence, in ms.
    pub min_silence_ms: u32,
    /// Where the Silero overlay goes when `min_silence_ms` differs from the directory's.
    pub scratch: PathBuf,
    /// The locale every stream transcribes (`en-US`; `auto` detects).
    pub language: String,
    /// The streaming lookahead preset, `None` for the model's default.
    pub lookahead: Option<i32>,
    /// How many streams (gateway connections) at once.
    pub max_streams: usize,
    /// How each connection is mapped.
    pub adapter: AdapterConfig,
}

/// What the engine thread reports once the model is up.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ready {
    /// The vendored library's version.
    pub version: String,
    /// The Silero directory mynah loaded, if any (the overlay when one was written).
    pub vad_dir: Option<PathBuf>,
}

type ConnId = u64;

#[derive(Debug)]
enum Command {
    Open {
        out: mpsc::UnboundedSender<String>,
        /// Holds nothing (a rendezvous): an answer nobody is there to take fails, and the stream goes.
        reply: std_mpsc::SyncSender<Result<ConnId, String>>,
    },
    Audio {
        conn: ConnId,
        f32le: Vec<u8>,
        /// The frame's share of its connection's waiting room, given back once the engine has heard it.
        room: OwnedSemaphorePermit,
    },
    Text {
        conn: ConnId,
        text: String,
        room: OwnedSemaphorePermit,
    },
    Close {
        conn: ConnId,
    },
}

/// The handle every connection uses to reach the engine thread.
#[derive(Debug, Clone)]
pub struct Engine {
    commands: std_mpsc::Sender<Command>,
}

impl Engine {
    /// Starts the engine thread, which loads the model and attaches Silero, and waits until it is up.
    ///
    /// # Errors
    /// The thread could not start, or the model, the VAD, the streaming check or the language check failed.
    pub fn start(config: EngineConfig) -> Result<(Self, Ready)> {
        let (commands, inbox) = std_mpsc::channel();
        let (ready_tx, ready_rx) = std_mpsc::sync_channel(1);
        thread::Builder::new()
            .name("mynah-engine".to_string())
            .spawn(move || run_engine(&config, &inbox, &ready_tx))
            .context("start the engine thread")?;
        let ready = ready_rx
            .recv()
            .context("the engine thread stopped before the model was up")?
            .map_err(|error| anyhow!(error))?;
        Ok((Self { commands }, ready))
    }

    fn send(&self, command: Command) -> Result<()> {
        self.commands
            .send(command)
            .map_err(|_closed| anyhow!("the engine thread has stopped"))
    }
}

/// The engine thread: the model and every stream live and die here.
fn run_engine(
    config: &EngineConfig,
    inbox: &std_mpsc::Receiver<Command>,
    ready: &std_mpsc::SyncSender<Result<Ready, String>>,
) {
    let model = match load(config) {
        Ok((model, vad_dir)) => {
            let up = Ready {
                version: ffi::version(),
                vad_dir,
            };
            if ready.send(Ok(up)).is_err() {
                return;
            }
            model
        }
        Err(error) => {
            if ready.send(Err(format!("{error:#}"))).is_err() {
                eprintln!("vulpine-mynah-stt-helper: {error:#}");
            }
            return;
        }
    };
    // From here on the engine is the helper: if this thread ends (a panic in a stream or an adapter), the process
    // exits, so the gateway's next dial fails and its hardpoint falls back, instead of a listener with no engine.
    let _exit_with_the_engine = ExitWithTheEngine;
    // Declared after the model, so every stream (each borrows it) is closed first.
    let mut conns: HashMap<ConnId, (Adapter<MynahStream<'_>>, mpsc::UnboundedSender<String>)> =
        HashMap::new();
    let mut next_id: ConnId = 1;
    while let Ok(command) = inbox.recv() {
        let (conn, frames) = match command {
            Command::Open { out, reply } => {
                let opened = if conns.len() >= config.max_streams {
                    Err(format!("{} streams open, the cap", conns.len()))
                } else {
                    model
                        .open_stream(&config.language, config.lookahead)
                        .map_err(|error| error.to_string())
                };
                let answer = opened.map(|stream| {
                    let id = next_id;
                    next_id += 1;
                    conns.insert(id, (Adapter::new(stream, config.adapter), out));
                    id
                });
                if let Err(std_mpsc::SendError(Ok(id))) = reply.send(answer) {
                    // The connection gave up waiting; its stream goes.
                    conns.remove(&id);
                }
                continue;
            }
            Command::Audio { conn, f32le, room } => {
                let frames = conns
                    .get_mut(&conn)
                    .map(|(adapter, _)| adapter.on_worker_audio(&f32le));
                drop(room);
                (conn, frames)
            }
            Command::Text { conn, text, room } => {
                let frames = conns
                    .get_mut(&conn)
                    .map(|(adapter, _)| adapter.on_worker_text(&text));
                drop(room);
                (conn, frames)
            }
            Command::Close { conn } => {
                conns.remove(&conn);
                continue;
            }
        };
        let Some((_, out)) = conns.get(&conn) else {
            continue;
        };
        let gone = frames
            .unwrap_or_default()
            .into_iter()
            .any(|frame| out.send(frame).is_err());
        if gone {
            conns.remove(&conn);
        }
    }
}

/// Ends the process when the engine thread ends after the model is up.
struct ExitWithTheEngine;

impl Drop for ExitWithTheEngine {
    fn drop(&mut self) {
        let why = if thread::panicking() {
            "panicked"
        } else {
            "stopped"
        };
        eprintln!("vulpine-mynah-stt-helper: the engine thread {why}; exiting");
        std::process::exit(70);
    }
}

/// The model, with Silero attached when configured, checked for streaming and for the language.
fn load(config: &EngineConfig) -> Result<(Model, Option<PathBuf>)> {
    let mut model = Model::load(&config.model_dir, config.quant)?;
    let vad_dir = match &config.vad_dir {
        Some(dir) => {
            let dir = vad::with_min_silence(dir, config.min_silence_ms, &config.scratch)
                .with_context(|| format!("Silero at {}", dir.display()))?;
            model.enable_vad(&dir)?;
            Some(dir)
        }
        None => None,
    };
    model.check_streaming()?;
    model.check_language(&config.language)?;
    model.reserve_batch(config.max_streams)?;
    let rate = model.sample_rate();
    if rate != 16_000 {
        bail!("the pack's features are {rate} Hz; the helper resamples the gateway's 24 kHz to 16 kHz only");
    }
    Ok((model, vad_dir))
}

/// Accepts the gateway's connections on `listener` until it fails, bridging each one in its own task. It needs tokio's
/// multi-thread runtime.
///
/// # Errors
/// Accepting on the listener failed.
pub async fn serve(listener: TcpListener, engine: Engine) -> Result<()> {
    loop {
        let (stream, _) = listener.accept().await.context("accept")?;
        // Small frames (speech start, then an interim) leave at once, not after the peer's delayed ACK.
        if let Err(error) = stream.set_nodelay(true) {
            eprintln!("vulpine-mynah-stt-helper: TCP_NODELAY: {error}");
        }
        let engine = engine.clone();
        tokio::spawn(async move {
            if let Err(error) = bridge(stream, &engine, Limits::default()).await {
                eprintln!("vulpine-mynah-stt-helper: {error:#}");
            }
        });
    }
}

/// Closes the connection's stream on the engine thread however the task ends.
struct CloseOnDrop<'engine> {
    engine: &'engine Engine,
    conn: ConnId,
}

impl Drop for CloseOnDrop<'_> {
    fn drop(&mut self) {
        if self
            .engine
            .send(Command::Close { conn: self.conn })
            .is_err()
        {
            eprintln!(
                "vulpine-mynah-stt-helper: the engine had stopped before connection {} closed",
                self.conn
            );
        }
    }
}

/// Opens a stream on the engine thread, or says why there is none.
///
/// This waits for the engine, which may be decoding another connection's audio. It runs where the handshake is
/// answered, which is not async code, so it blocks the thread and tells tokio so.
fn open_stream(
    engine: &Engine,
    out: mpsc::UnboundedSender<String>,
) -> Result<CloseOnDrop<'_>, String> {
    let (reply, answer) = std_mpsc::sync_channel(0);
    engine
        .send(Command::Open { out, reply })
        .map_err(|error| error.to_string())?;
    let conn = block_in_place(|| answer.recv_timeout(HANDSHAKE_TIMEOUT))
        .map_err(|_late| "the engine did not answer in time".to_string())??;
    Ok(CloseOnDrop { engine, conn })
}

/// What a frame counts for in its connection's waiting room.
fn frame_cost(message: &Message) -> u32 {
    u32::try_from(message.len().max(MIN_FRAME_COST)).unwrap_or(u32::MAX)
}

/// One gateway connection: its request, then a stream (refused at the cap, so the handshake fails and the gateway
/// falls back), then frames both ways.
async fn bridge(stream: TcpStream, engine: &Engine, limits: Limits) -> Result<()> {
    let (out, mut frames) = mpsc::unbounded_channel();
    let mut opened = None;
    let answer = |request: &Request, response: Response| -> Result<Response, ErrorResponse> {
        if let Some(refused) = browser_refusal(request) {
            return Err(refused);
        }
        match open_stream(engine, out) {
            Ok(stream) => {
                opened = Some(stream);
                Ok(response)
            }
            Err(why) => {
                eprintln!("vulpine-mynah-stt-helper: no stream for the gateway: {why}");
                Err(refusal(StatusCode::SERVICE_UNAVAILABLE, &why))
            }
        }
    };
    let worker = timeout(
        HANDSHAKE_TIMEOUT,
        accept_hdr_async_with_config(stream, answer, Some(ws_config())),
    )
    .await
    .context("the gateway's handshake did not finish in time")?
    .context("the gateway's handshake")?;
    let open = opened.context("the handshake finished with no stream")?;
    let conn = open.conn;
    let (mut worker_tx, mut worker_rx) = worker.split();
    let waiting_room = Arc::new(Semaphore::new(limits.waiting_bytes));
    // The frame read last, while it waits for room; nothing more is read until it has it.
    let mut waiting: Option<Message> = None;
    let mut watch = PeerWatch::new(limits.peer, Instant::now());
    loop {
        let cost = waiting.as_ref().map_or(0, frame_cost);
        tokio::select! {
            message = worker_rx.next(), if waiting.is_none() => {
                watch.heard(Instant::now());
                match message {
                    Some(Ok(message @ (Message::Binary(_) | Message::Text(_)))) => {
                        waiting = Some(message);
                    }
                    Some(Ok(Message::Close(_))) | None => break,
                    Some(Ok(_)) => {}
                    Some(Err(error)) => return Err(error).context("read from the gateway"),
                }
            }
            room = Arc::clone(&waiting_room).acquire_many_owned(cost), if waiting.is_some() => {
                let room = room.context("the waiting room closed")?;
                match waiting.take() {
                    Some(Message::Binary(f32le)) => {
                        engine.send(Command::Audio { conn, f32le, room })?;
                    }
                    Some(Message::Text(text)) => engine.send(Command::Text { conn, text, room })?,
                    _ => {}
                }
                // The peer could not be heard while its frame waited; that was not its silence.
                watch.heard(Instant::now());
            }
            frame = frames.recv() => match frame {
                Some(text) => timeout(FRAME_WRITE_TIMEOUT, worker_tx.send(Message::Text(text)))
                    .await
                    .context("send to the gateway timed out")?
                    .context("send to the gateway")?,
                None => break,
            },
            () = sleep_until(watch.due()), if waiting.is_none() => {
                if watch.check(Instant::now()) == PeerCheck::Gone {
                    bail!("the gateway sent nothing for {:?}, not even a pong", limits.peer.gone_after);
                }
                timeout(FRAME_WRITE_TIMEOUT, worker_tx.send(Message::Ping(Vec::new())))
                    .await
                    .context("ping the gateway timed out")?
                    .context("ping the gateway")?;
            }
        }
    }
    match timeout(CLOSE_TIMEOUT, worker_tx.close()).await {
        Ok(Ok(())) => {}
        Ok(Err(error)) => {
            eprintln!("vulpine-mynah-stt-helper: closing the gateway's connection: {error}");
        }
        Err(_) => eprintln!("vulpine-mynah-stt-helper: closing the gateway's connection timed out"),
    }
    Ok(())
}

/// `dir` exists and is a directory.
///
/// # Errors
/// It does not.
pub fn require_dir(dir: &Path, what: &str) -> Result<()> {
    if dir.is_dir() {
        Ok(())
    } else {
        bail!("the {what} {} is not a directory", dir.display())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Mutex,
    };

    use tokio::{
        io::{AsyncReadExt as _, AsyncWriteExt as _},
        task::JoinHandle,
    };
    use tokio_tungstenite::{
        connect_async,
        tungstenite::{client::IntoClientRequest as _, Error as WsError},
    };

    use super::*;

    const WAIT: Duration = Duration::from_secs(5);
    const LIMITS: Limits = Limits {
        peer: PeerLimits {
            ping_every: Duration::from_millis(50),
            gone_after: Duration::from_millis(400),
        },
        waiting_bytes: 8 * 1024,
    };

    /// An engine with no model: it counts the streams open and keeps the audio frames it is given until told to hear
    /// them, which is what a slow model does.
    #[derive(Default)]
    struct Fake {
        opened: AtomicUsize,
        closed: AtomicUsize,
        kept: Mutex<Vec<(Vec<u8>, OwnedSemaphorePermit)>>,
    }

    fn fake_engine(cap: usize) -> (Engine, Arc<Fake>) {
        let (commands, inbox) = std_mpsc::channel();
        let fake = Arc::new(Fake::default());
        let seen = Arc::clone(&fake);
        thread::spawn(move || {
            // Kept, as the engine keeps each connection's sender: dropping it would end the connection.
            let mut outs = Vec::new();
            for command in inbox {
                match command {
                    Command::Open { out, reply } => {
                        let open = seen.opened.load(Ordering::SeqCst);
                        if open >= cap {
                            reply.send(Err("the cap".to_string())).unwrap();
                        } else {
                            outs.push(out);
                            reply.send(Ok(1)).unwrap();
                            seen.opened.store(open + 1, Ordering::SeqCst);
                        }
                    }
                    Command::Audio { f32le, room, .. } => {
                        seen.kept.lock().unwrap().push((f32le, room));
                    }
                    Command::Text { .. } => {}
                    Command::Close { .. } => {
                        seen.closed.fetch_add(1, Ordering::SeqCst);
                    }
                }
            }
        });
        (Engine { commands }, fake)
    }

    /// A listener for one connection.
    async fn door(engine: Engine) -> (std::net::SocketAddr, JoinHandle<Result<()>>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let bridged = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            bridge(stream, &engine, LIMITS).await
        });
        (address, bridged)
    }

    async fn until(what: &str, done: impl Fn() -> bool) {
        timeout(WAIT, async {
            while !done() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap_or_else(|_late| panic!("never: {what}"));
    }

    fn status<T>(refused: Result<T, WsError>) -> StatusCode {
        match refused {
            Err(WsError::Http(answer)) => answer.status(),
            Ok(_) => panic!("let in, not refused"),
            Err(error) => panic!("not an HTTP refusal: {error}"),
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_web_page_is_refused_and_takes_no_stream() {
        let (engine, fake) = fake_engine(2);
        let (address, bridged) = door(engine).await;
        let mut request = format!("ws://{address}/stt").into_client_request().unwrap();
        request
            .headers_mut()
            .insert("origin", "https://example.com".parse().unwrap());
        assert_eq!(status(connect_async(request).await), StatusCode::FORBIDDEN);
        assert!(bridged.await.unwrap().is_err());
        assert_eq!(fake.opened.load(Ordering::SeqCst), 0);
    }

    /// Two clients that connect and never finish the request must not lock the gateway out for the handshake's 3 s.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_unfinished_handshake_takes_no_stream_and_is_dropped() {
        let (engine, fake) = fake_engine(1);
        let (address, bridged) = door(engine.clone()).await;
        let mut unfinished = TcpStream::connect(address).await.unwrap();
        unfinished
            .write_all(b"GET /stt HTTP/1.1\r\nHost: x\r\n")
            .await
            .unwrap();
        let (address, _second) = door(engine).await;
        connect_async(format!("ws://{address}/stt")).await.unwrap();
        assert_eq!(fake.opened.load(Ordering::SeqCst), 1);
        assert!(timeout(WAIT, bridged).await.unwrap().unwrap().is_err());
        assert_eq!(unfinished.read(&mut [0; 16]).await.unwrap_or(0), 0);
    }

    /// The gateway falls back when the handshake is refused, so a helper at its cap must not answer 101.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn at_the_cap_the_handshake_is_refused() {
        let (engine, _fake) = fake_engine(0);
        let (address, _bridged) = door(engine).await;
        let refused = connect_async(format!("ws://{address}/stt")).await;
        assert_eq!(status(refused), StatusCode::SERVICE_UNAVAILABLE);
    }

    /// A closed microphone sends nothing for as long as it likes, and its connection and stream stay.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_quiet_gateway_keeps_its_stream() {
        let (engine, fake) = fake_engine(1);
        let (address, bridged) = door(engine).await;
        let (mut gateway, _) = connect_async(format!("ws://{address}/stt")).await.unwrap();
        let quiet = timeout(LIMITS.peer.gone_after * 3, async {
            while let Some(message) = gateway.next().await {
                assert!(matches!(message, Ok(Message::Ping(_))), "{message:?}");
            }
        })
        .await;
        assert!(quiet.is_err(), "the helper closed a quiet connection");
        assert_eq!(fake.closed.load(Ordering::SeqCst), 0);
        gateway.send(Message::Binary(vec![7; 16])).await.unwrap();
        until("the frame after the quiet", || {
            fake.kept.lock().unwrap().len() == 1
        })
        .await;
        gateway.close(None).await.unwrap();
        bridged.await.unwrap().unwrap();
        until("the stream closed", || {
            fake.closed.load(Ordering::SeqCst) == 1
        })
        .await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_client_that_answers_nothing_gives_its_stream_back() {
        let (engine, fake) = fake_engine(1);
        let (address, bridged) = door(engine).await;
        // Open and never read again, so no ping is answered.
        let (_hung, _) = connect_async(format!("ws://{address}/stt")).await.unwrap();
        let ended = timeout(WAIT, bridged).await.unwrap().unwrap();
        assert!(format!("{:#}", ended.unwrap_err()).contains("not even a pong"));
        until("the stream closed", || {
            fake.closed.load(Ordering::SeqCst) == 1
        })
        .await;
    }

    /// With the engine behind, a fast sender is held at the bound; once the engine hears the frames, every one has
    /// arrived, in order.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_fast_sender_waits_for_the_engine_and_loses_nothing() {
        const FRAMES: u8 = 20;
        const FRAME_BYTES: usize = 2 * 1024;
        let (engine, fake) = fake_engine(1);
        let (address, bridged) = door(engine).await;
        let (mut gateway, _) = connect_async(format!("ws://{address}/stt")).await.unwrap();
        for n in 0..FRAMES {
            gateway
                .send(Message::Binary(vec![n; FRAME_BYTES]))
                .await
                .unwrap();
        }
        let bound = LIMITS.waiting_bytes / FRAME_BYTES;
        until("the waiting room filled", || {
            fake.kept.lock().unwrap().len() == bound
        })
        .await;
        // Longer than the silence that ends a connection: the wait is the engine's, not the client's.
        tokio::time::sleep(LIMITS.peer.gone_after * 2).await;
        let mut heard = Vec::new();
        assert_eq!(fake.kept.lock().unwrap().len(), bound);
        while heard.len() < usize::from(FRAMES) {
            let kept = std::mem::take(&mut *fake.kept.lock().unwrap());
            assert!(kept.len() <= bound, "{} frames waiting", kept.len());
            heard.extend(kept.into_iter().map(|(f32le, _room)| f32le[0]));
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(heard, (0..FRAMES).collect::<Vec<_>>());
        gateway.close(None).await.unwrap();
        bridged.await.unwrap().unwrap();
    }
}
