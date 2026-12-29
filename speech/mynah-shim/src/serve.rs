//! The carrier: the gateway's worker-wire WebSocket on loopback, bridged to one mynah-asr stream per connection.

use anyhow::{bail, Result};
pub use stt_shim_wire::carrier::UPSTREAM_CONNECT_TIMEOUT;
use stt_shim_wire::{
    carrier::{self, CarrierConfig},
    loopback::check_ws_upstream,
};
use tokio::net::TcpListener;

use crate::mapper::{Mapper, MapperConfig};

/// Maximum locale tag length accepted in `ShimConfig::new`.
const MAX_LANGUAGE_BYTES: usize = 64;

/// The query keys the shim sets itself: it always streams f32le at 16 kHz, mynah's one rate.
const OWNED_KEYS: [&str; 2] = ["format", "rate"];

fn decode_query_key_lower(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(val) = u8::from_str_radix(hex, 16) {
                    out.push(val.to_ascii_lowercase());
                    i += 3;
                    continue;
                }
            }
        }
        out.push(bytes[i].to_ascii_lowercase());
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// What every connection is bridged to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShimConfig {
    /// mynah's stream url with the shim's query added, such as
    /// `ws://127.0.0.1:8090/v1/audio/stream?format=f32le&lang=en-US`; loopback only.
    pub upstream: String,
    /// How the mapper ends an utterance.
    pub mapper: MapperConfig,
    /// Speak the typed binary frames of [`stt_shim_wire::worker_protocol`] with a client that offers them.
    pub worker_protocol: bool,
}

impl ShimConfig {
    /// A config for mynah's stream at `upstream` (`ws://<loopback>:<port>/v1/audio/stream`, optionally with its own
    /// `model=` or `lookahead=`). The shim adds `format=f32le`, and `lang=<language>` unless `language` is empty or
    /// the url names a `lang` already.
    ///
    /// # Errors
    /// The url is not `ws://` on a loopback host, it sets `format` or `rate` itself, or `language` is not a locale tag
    /// (letters, digits and `-`).
    pub fn new(upstream: &str, language: &str, mapper: MapperConfig) -> Result<Self> {
        check_ws_upstream(upstream)?;
        if upstream.matches('?').count() > 1 {
            bail!("the upstream url contains multiple query delimiters");
        }
        let keys: Vec<String> = upstream
            .split_once('?')
            .map(|(_, query)| {
                query
                    .split(['&', ';'])
                    .filter_map(|pair| pair.split('=').next())
                    .map(decode_query_key_lower)
                    .collect()
            })
            .unwrap_or_default();
        if let Some(key) = keys.iter().find(|key| OWNED_KEYS.contains(&key.as_str())) {
            bail!("the upstream sets {key}= itself; the shim streams f32le at 16 kHz and owns format= and rate=");
        }
        if language.len() > MAX_LANGUAGE_BYTES
            || language.starts_with('-')
            || language.ends_with('-')
            || language.contains("--")
            || !language
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-')
        {
            bail!("the language is not a valid locale tag such as en-US");
        }
        let mut url = upstream.to_string();
        let mut add = |pair: String| {
            if !url.ends_with('?') && !url.ends_with('&') {
                url.push(if url.contains('?') { '&' } else { '?' });
            }
            url.push_str(&pair);
        };
        add("format=f32le".to_string());
        if !language.is_empty() && !keys.iter().any(|k| k == "lang") {
            add(format!("lang={language}"));
        }
        Ok(Self {
            upstream: url,
            mapper,
            worker_protocol: false,
        })
    }
}

/// Accepts the gateway's connections on `listener` until it fails, bridging each one in its own task.
///
/// # Errors
/// Accepting on the listener failed.
pub async fn serve(listener: TcpListener, config: ShimConfig) -> Result<()> {
    let carrier_config = CarrierConfig::new("vulpine-mynah-stt", "mynah-asr", &config.upstream)?
        .with_worker_protocol(config.worker_protocol);
    let mapper = config.mapper;
    carrier::serve(listener, carrier_config, move || Mapper::new(mapper)).await
}
