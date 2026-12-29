//! Wyoming events: a JSON header line, then `data_length` bytes of JSON data and `payload_length` bytes of payload.
//!
//! The same framing the gateway's Wyoming client reads and writes, with the same bounds, so a header or block the gateway would refuse is refused here too.

use anyhow::{bail, Context as _, Result};
use serde_json::{json, Map, Value};
use tokio::io::{AsyncBufReadExt as _, AsyncRead, AsyncReadExt as _, BufReader};

/// The Wyoming protocol version the header carries (the one the gateway sends).
pub const PROTOCOL_VERSION: &str = "1.10.2";
/// A header line longer than this is refused (Wyoming headers are a few hundred bytes).
pub const HEADER_MAX_BYTES: u64 = 64 * 1024;
/// A data block or payload larger than this is refused (the gateway's own bound per event).
pub const BLOCK_MAX_BYTES: usize = 1024 * 1024;

/// One Wyoming event.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Event {
    /// The header's `type`, such as `synthesize` or `audio-chunk`.
    pub kind: String,
    /// The header's inline `data` merged with its data block.
    pub data: Map<String, Value>,
    /// The payload bytes (PCM for an `audio-chunk`).
    pub payload: Vec<u8>,
}

impl Event {
    /// An event with `data` (an object, or nothing) and no payload.
    #[must_use]
    pub fn new(kind: &str, data: Option<Value>) -> Self {
        let data = match data {
            Some(Value::Object(map)) => map,
            _ => Map::new(),
        };
        Self {
            kind: kind.to_string(),
            data,
            payload: Vec::new(),
        }
    }

    /// The same event carrying `payload`.
    #[must_use]
    pub fn with_payload(mut self, payload: Vec<u8>) -> Self {
        self.payload = payload;
        self
    }

    /// The event's bytes: the header line, the data block, then the payload.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let mut header = json!({ "type": self.kind, "version": PROTOCOL_VERSION });
        let body = if self.data.is_empty() {
            Vec::new()
        } else {
            Value::Object(self.data.clone()).to_string().into_bytes()
        };
        if !body.is_empty() {
            header["data_length"] = json!(body.len());
        }
        if !self.payload.is_empty() {
            header["payload_length"] = json!(self.payload.len());
        }
        let mut out = header.to_string().into_bytes();
        out.push(b'\n');
        out.extend(body);
        out.extend_from_slice(&self.payload);
        out
    }
}

fn length(header: &Map<String, Value>, key: &str) -> Result<usize> {
    let Some(value) = header.get(key) else {
        return Ok(0);
    };
    let length = value
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .with_context(|| format!("wyoming {key} is not a length"))?;
    if length > BLOCK_MAX_BYTES {
        bail!("wyoming {key} {length} is over {BLOCK_MAX_BYTES} bytes");
    }
    Ok(length)
}

/// The next event, or `None` at the end of the stream.
///
/// # Errors
/// A header that is not a JSON object with a `type`, a block over its bound, or a short read.
pub async fn read_event<R>(reader: &mut BufReader<R>) -> Result<Option<Event>>
where
    R: AsyncRead + Unpin,
{
    let mut line = Vec::new();
    let read = (&mut *reader)
        .take(HEADER_MAX_BYTES)
        .read_until(b'\n', &mut line)
        .await?;
    if read == 0 {
        return Ok(None);
    }
    if line.last() != Some(&b'\n') {
        bail!("wyoming header line is unterminated or over {HEADER_MAX_BYTES} bytes");
    }
    let Value::Object(header) = serde_json::from_slice::<Value>(&line)? else {
        bail!("wyoming header is not an object");
    };
    let kind = header
        .get("type")
        .and_then(Value::as_str)
        .context("wyoming header has no type")?
        .to_string();
    let mut data = match header.get("data") {
        Some(Value::Object(inline)) => inline.clone(),
        _ => Map::new(),
    };
    let data_length = length(&header, "data_length")?;
    if data_length > 0 {
        let mut block = vec![0; data_length];
        reader.read_exact(&mut block).await?;
        if let Value::Object(more) = serde_json::from_slice::<Value>(&block)? {
            data.extend(more);
        }
    }
    let mut payload = vec![0; length(&header, "payload_length")?];
    reader.read_exact(&mut payload).await?;
    Ok(Some(Event {
        kind,
        data,
        payload,
    }))
}

/// The format fields every audio event carries: 16-bit mono PCM at `rate`.
#[must_use]
pub fn audio_format(rate: u32) -> Value {
    json!({ "rate": rate, "width": 2, "channels": 1 })
}

/// The `info` answer to `describe`: one TTS program that renders a whole `synthesize` per request. It does not take
/// text in chunks, so the gateway speaks to it plainly (`supports_synthesize_streaming: false`).
#[must_use]
pub fn info(program: &str, voices: &[String]) -> Event {
    let voices: Vec<Value> = voices
        .iter()
        .map(|name| {
            json!({
                "name": name,
                "description": name,
                "attribution": { "name": "", "url": "" },
                "installed": true,
                "version": null,
                "languages": [],
            })
        })
        .collect();
    Event::new(
        "info",
        Some(json!({
            "tts": [{
                "name": program,
                "description": "an OpenAI-speech server behind vulpine-openai-speech",
                "attribution": { "name": "vulpine", "url": "" },
                "installed": true,
                "version": env!("CARGO_PKG_VERSION"),
                "voices": voices,
                "supports_synthesize_streaming": false,
            }],
        })),
    )
}
