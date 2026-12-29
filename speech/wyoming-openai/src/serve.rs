//! The server: Wyoming on loopback for the gateway, splitting multi-sentence replies and pipelining one ahead.

use std::{sync::Arc, time::Duration};

use anyhow::{Context as _, Result};
use serde_json::{json, Map, Value};
use tokio::{
    io::{AsyncBufReadExt as _, AsyncWriteExt as _, BufReader},
    net::{
        tcp::{OwnedReadHalf, OwnedWriteHalf},
        TcpListener, TcpStream,
    },
    sync::{mpsc, Semaphore},
    task::JoinHandle,
    time::timeout,
};

use crate::{
    config::{
        default_accepted_media_types, validate_media_types, validate_upstream_path,
        DEFAULT_UPSTREAM_PATH,
    },
    http::{Response, Upstream},
    pcm::{is_wav_media_type, EvenBytes, WavStripper},
    sentences::split_sentences,
    wyoming::{self, audio_format, Event},
};

/// The default OpenAI speech route under the upstream's base url.
pub const SPEECH_PATH: &str = DEFAULT_UPSTREAM_PATH;
/// How long the speech server may take to answer its response head. qwentts.cpp opens the stream on its first
/// chunk; preowned answers only once the whole render is done, so a long reply waits here.
pub const HEAD_TIMEOUT: Duration = Duration::from_secs(30);
/// How long the body may go quiet between pieces before the render is an error (the gateway's own per-event bound).
pub const PIECE_TIMEOUT: Duration = Duration::from_secs(10);
/// Maximum concurrent Wyoming client connections served at once.
pub const MAX_CONNECTIONS: usize = 64;
/// Maximum time allowed to write one Wyoming event to a loopback peer.
const PEER_WRITE_TIMEOUT: Duration = Duration::from_secs(10);
/// The most of an error answer's body the shim reads, and the most of its words it forwards.
const ERROR_BODY_MAX_BYTES: usize = 4096;
const ERROR_WORDS_MAX_CHARS: usize = 160;
/// Body pieces in flight between the HTTP reader and the Wyoming writer.
const PIECES_IN_FLIGHT: usize = 16;

/// What every connection renders through.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShimConfig {
    /// The speech server's loopback base url.
    pub upstream: Upstream,
    /// The upstream route path POSTed under `upstream` (default: `/v1/audio/speech`).
    pub upstream_path: String,
    /// Accepted response `Content-Type` media types (default: `audio/pcm`, `audio/l16`, `application/octet-stream`).
    pub accepted_media_types: Vec<String>,
    /// The rate the server's raw PCM is at (24 kHz for preowned and qwentts.cpp); `audio-start` names it.
    pub rate: u32,
    /// The `voice` sent when `synthesize` names none (preowned requires one).
    pub voice: Option<String>,
    /// The `model` sent, if any.
    pub model: Option<String>,
    /// The `language` sent, if any (qwentts.cpp reads it; preowned ignores it).
    pub language: Option<String>,
    /// The program name `info` reports.
    pub program: String,
}

impl ShimConfig {
    /// Constructs a config for `upstream` with default route, accepted media types, rate (24 kHz), and program name.
    #[must_use]
    pub fn new(upstream: Upstream) -> Self {
        Self {
            upstream,
            upstream_path: SPEECH_PATH.to_string(),
            accepted_media_types: default_accepted_media_types(),
            rate: 24_000,
            voice: None,
            model: None,
            language: None,
            program: "openai-speech".to_string(),
        }
    }

    /// Validates the configured upstream path and accepted media types.
    ///
    /// # Errors
    /// `upstream_path` or `accepted_media_types` is invalid.
    pub fn validate(&self) -> Result<()> {
        validate_upstream_path(&self.upstream_path)?;
        validate_media_types(&self.accepted_media_types)?;
        Ok(())
    }

    /// The JSON body of one speech request for `text`, in `voice` when `synthesize` named one.
    #[must_use]
    pub fn request_body(&self, text: &str, voice: Option<&str>) -> Value {
        let mut body = json!({ "input": text, "response_format": "pcm" });
        if let Some(voice) = voice.or(self.voice.as_deref()) {
            body["voice"] = json!(voice);
        }
        if let Some(model) = &self.model {
            body["model"] = json!(model);
        }
        if let Some(language) = &self.language {
            body["language"] = json!(language);
        }
        body
    }
}

/// Accepts the gateway's connections on `listener` until accepting fails, serving each in its own task.
///
/// # Errors
/// Accepting on the listener failed.
pub async fn serve(listener: TcpListener, config: Arc<ShimConfig>) -> Result<()> {
    let permits = Arc::new(Semaphore::new(MAX_CONNECTIONS));
    loop {
        let (stream, _) = listener.accept().await.context("accept")?;
        let Ok(permit) = Arc::clone(&permits).try_acquire_owned() else {
            eprintln!("vulpine-openai-speech: connection limit ({MAX_CONNECTIONS}) reached; dropping peer");
            drop(stream);
            continue;
        };
        let config = Arc::clone(&config);
        tokio::spawn(async move {
            let _permit = permit;
            if let Err(error) = connection(stream, &config).await {
                eprintln!("vulpine-openai-speech: {error:#}");
            }
        });
    }
}

/// One Wyoming connection: `describe` answers `info`, each `synthesize` renders; anything else is ignored.
async fn connection(stream: TcpStream, config: &ShimConfig) -> Result<()> {
    stream.set_nodelay(true)?;
    let (read_half, mut writer) = stream.into_split();
    let mut reader = BufReader::new(read_half);
    while let Some(event) = wyoming::read_event(&mut reader).await? {
        match event.kind.as_str() {
            "describe" => {
                let voices: Vec<String> = config.voice.iter().cloned().collect();
                send(&mut writer, &wyoming::info(&config.program, &voices)).await?;
            }
            "synthesize" => {
                if render(&mut reader, &mut writer, config, &event.data).await? == Ended::PeerGone {
                    return Ok(());
                }
            }
            _ => {}
        }
    }
    Ok(())
}

async fn send(writer: &mut OwnedWriteHalf, event: &Event) -> Result<()> {
    timeout(PEER_WRITE_TIMEOUT, writer.write_all(&event.encode()))
        .await
        .with_context(|| format!("wyoming peer write timed out after {PEER_WRITE_TIMEOUT:?}"))??;
    Ok(())
}

/// How a render ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ended {
    /// `audio-stop` or `error` was sent; the connection may carry another request.
    Answered,
    /// The Wyoming peer closed; the speech request was dropped with it.
    PeerGone,
}

/// What the HTTP side hands the Wyoming side.
#[derive(Debug)]
enum Upstreamed {
    /// The server answered 200 with raw PCM: the stream is open.
    Opened,
    /// A piece of body.
    Piece(Vec<u8>),
    /// The body ended cleanly.
    End,
    /// The request failed; the words go to the gateway as `error`.
    Failed(String),
}

/// Aborts the HTTP task when the render ends any way at all, which drops its connection: qwentts.cpp then sees its
/// next chunk write fail and stops generating (`client_gone`).
struct AbortOnDrop(JoinHandle<()>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// A spawned prefetch task that aborts on drop even if cancelled while awaiting [`Self::join`].
struct AbortTask<T>(Option<JoinHandle<T>>);

impl<T> AbortTask<T> {
    fn new(handle: JoinHandle<T>) -> Self {
        Self(Some(handle))
    }

    async fn join(mut self) -> Result<T> {
        let handle = self.0.as_mut().context("prefetch task already joined")?;
        let joined = handle.await;
        self.0 = None;
        joined.context("the speech prefetch task failed")
    }
}

impl<T> Drop for AbortTask<T> {
    fn drop(&mut self) {
        if let Some(handle) = self.0.take() {
            handle.abort();
        }
    }
}

async fn render(
    reader: &mut BufReader<OwnedReadHalf>,
    writer: &mut OwnedWriteHalf,
    config: &ShimConfig,
    data: &Map<String, Value>,
) -> Result<Ended> {
    let text = data
        .get("text")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let sentences = split_sentences(text);
    if sentences.is_empty() {
        let error = Event::new(
            "error",
            Some(json!({ "text": "synthesize has no text", "code": "no_text" })),
        );
        send(writer, &error).await?;
        return Ok(Ended::Answered);
    }
    let voice = data
        .get("voice")
        .and_then(|voice| voice.get("name"))
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty());
    let bodies: Vec<Vec<u8>> = sentences
        .iter()
        .map(|sentence| {
            config
                .request_body(sentence, voice)
                .to_string()
                .into_bytes()
        })
        .collect();
    let (tx, mut rx) = mpsc::channel(PIECES_IN_FLIGHT);
    let upstream = config.upstream.clone();
    let upstream_path = config.upstream_path.clone();
    let accepted_media_types = config.accepted_media_types.clone();
    let rate = config.rate;
    let _request = AbortOnDrop(tokio::spawn(async move {
        if let Err(error) = request_pipeline(
            &upstream,
            &upstream_path,
            &accepted_media_types,
            rate,
            bodies,
            &tx,
        )
        .await
        {
            // A send fails only once the render has ended, when nobody needs the words.
            drop(tx.send(Upstreamed::Failed(format!("{error:#}"))).await);
        }
    }));
    let format = audio_format(config.rate);
    let mut watch_peer = true;
    loop {
        tokio::select! {
            biased;
            next = rx.recv() => {
                let (event, last) = match next {
                    Some(Upstreamed::Opened) => (Event::new("audio-start", Some(format.clone())), false),
                    Some(Upstreamed::Piece(samples)) => (
                        Event::new("audio-chunk", Some(format.clone())).with_payload(samples),
                        false,
                    ),
                    Some(Upstreamed::End) => (Event::new("audio-stop", None), true),
                    Some(Upstreamed::Failed(words)) => (upstream_error(&words), true),
                    None => (upstream_error("the speech request ended without an answer"), true),
                };
                if send(writer, &event).await.is_err() {
                    return Ok(Ended::PeerGone);
                }
                if last {
                    return Ok(Ended::Answered);
                }
            }
            // A closed peer ends the render: dropping `_request` closes all in-flight HTTP streams. Bytes that arrive
            // mid-render stay buffered for the next request, and the watch stops until then.
            peer = reader.fill_buf(), if watch_peer => match peer {
                Ok([]) | Err(_) => return Ok(Ended::PeerGone),
                Ok(_) => watch_peer = false,
            },
        }
    }
}

/// The `error` the gateway gets for a failed request: the words on one line, bounded.
fn upstream_error(words: &str) -> Event {
    let words: String = words
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .take(ERROR_WORDS_MAX_CHARS)
        .collect();
    Event::new("error", Some(json!({ "text": words, "code": "upstream" })))
}

struct OpenedSentence {
    response: Response<TcpStream>,
    is_wav: bool,
    content_type: Option<String>,
}

/// Opens one sentence POST, validates status and media type, and returns the open HTTP response.
async fn open_sentence(
    upstream: Upstream,
    path: String,
    accepted: Vec<String>,
    body: Vec<u8>,
) -> Result<OpenedSentence> {
    let mut response = timeout(
        HEAD_TIMEOUT,
        upstream.post_json_accepting(&path, &accepted, &body),
    )
    .await
    .with_context(|| format!("the speech server sent no answer within {HEAD_TIMEOUT:?}"))??;
    if response.status != 200 {
        let answer = timeout(PIECE_TIMEOUT, response.read_bounded(ERROR_BODY_MAX_BYTES))
            .await
            .ok()
            .and_then(Result::ok)
            .unwrap_or_default();
        anyhow::bail!(
            "the speech server answered {}: {}",
            response.status,
            error_message(&answer)
        );
    }
    if let Some(media) = response.content_type.as_deref() {
        if !accepted.iter().any(|allowed| allowed == media) {
            anyhow::bail!(
                "the speech server answered {media}, not in accepted media types ({})",
                accepted.join(", ")
            );
        }
    }
    let is_wav = response
        .content_type
        .as_deref()
        .is_some_and(is_wav_media_type);
    let content_type = response.content_type.clone();
    Ok(OpenedSentence {
        response,
        is_wav,
        content_type,
    })
}

/// Renders sentences in order: sentence 0 is POSTed alone so first audio lands without contention, then sentence
/// `i+1` is prefetched one request ahead while sentence `i`'s audio streams out.
async fn request_pipeline(
    upstream: &Upstream,
    upstream_path: &str,
    accepted_media_types: &[String],
    rate: u32,
    bodies: Vec<Vec<u8>>,
    tx: &mpsc::Sender<Upstreamed>,
) -> Result<()> {
    let path = validate_upstream_path(upstream_path)?;
    let accepted = validate_media_types(accepted_media_types)?;
    let mut iter = bodies.into_iter();
    let Some(first_body) = iter.next() else {
        anyhow::bail!("synthesize has no text");
    };

    let mut current =
        open_sentence(upstream.clone(), path.clone(), accepted.clone(), first_body).await?;
    let expected_wav = current.is_wav;
    let mut opened_sent = false;
    let mut pending_body = iter.next();

    loop {
        if tx.is_closed() {
            return Ok(());
        }
        let prefetched = pending_body.take().map(|next_body| {
            AbortTask::new(tokio::spawn(open_sentence(
                upstream.clone(),
                path.clone(),
                accepted.clone(),
                next_body,
            )))
        });

        let keep_going = stream_sentence(
            &mut current.response,
            current.is_wav,
            rate,
            &mut opened_sent,
            tx,
        )
        .await?;
        if !keep_going {
            return Ok(());
        }

        let Some(prefetched) = prefetched else {
            break;
        };

        let next = prefetched.join().await??;
        if next.is_wav != expected_wav {
            anyhow::bail!(
                "the speech server changed format mid-reply ({:?} vs {:?})",
                current.content_type,
                next.content_type
            );
        }
        current = next;
        pending_body = iter.next();
    }

    if !opened_sent && tx.send(Upstreamed::Opened).await.is_err() {
        return Ok(());
    }
    drop(tx.send(Upstreamed::End).await);
    Ok(())
}

/// Drains one sentence's HTTP body into aligned 16-bit PCM pieces, stripping any WAV header when `is_wav`.
async fn stream_sentence(
    response: &mut Response<TcpStream>,
    is_wav: bool,
    rate: u32,
    opened_sent: &mut bool,
    tx: &mpsc::Sender<Upstreamed>,
) -> Result<bool> {
    let mut wav = is_wav.then(|| WavStripper::new(rate));
    let mut even = EvenBytes::new();
    if !is_wav && !*opened_sent {
        if tx.send(Upstreamed::Opened).await.is_err() {
            return Ok(false);
        }
        *opened_sent = true;
    }
    loop {
        let piece = timeout(PIECE_TIMEOUT, response.next_piece())
            .await
            .with_context(|| {
                format!("the speech server went quiet for {PIECE_TIMEOUT:?} mid-body")
            })??;
        let Some(piece) = piece else {
            break;
        };
        let pcm_bytes = if let Some(stripper) = wav.as_mut() {
            let out = stripper.push(&piece)?;
            if stripper.is_ready() && !*opened_sent {
                if tx.send(Upstreamed::Opened).await.is_err() {
                    return Ok(false);
                }
                *opened_sent = true;
            }
            out
        } else {
            piece
        };
        if pcm_bytes.is_empty() {
            continue;
        }
        let samples = even.push(&pcm_bytes);
        if samples.is_empty() {
            continue;
        }
        if tx.send(Upstreamed::Piece(samples)).await.is_err() {
            return Ok(false);
        }
    }
    if let Some(stripper) = wav.as_ref() {
        stripper.finish()?;
    }
    if even.finish().is_some() {
        eprintln!("vulpine-openai-speech: a body ended on half a sample; that byte is dropped");
    }
    Ok(true)
}

/// The words of an error answer: OpenAI's `{"error": {"message"}}` envelope, else the body's text.
fn error_message(body: &[u8]) -> String {
    let parsed: Option<Value> = serde_json::from_slice(body).ok();
    let message = parsed.as_ref().and_then(|value| {
        value
            .get("error")
            .and_then(|error| error.get("message").or(Some(error)))
            .or_else(|| value.get("message"))
            .and_then(Value::as_str)
            .map(str::to_string)
    });
    message.unwrap_or_else(|| String::from_utf8_lossy(body).trim().to_string())
}
