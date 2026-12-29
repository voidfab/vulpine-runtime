//! The carrier: the gateway's worker-wire WebSocket on loopback, bridged to one Realtime session per connection.

use anyhow::Result;
pub use stt_shim_wire::carrier::UPSTREAM_CONNECT_TIMEOUT;
use stt_shim_wire::{
    carrier::{self, CarrierConfig},
    loopback::check_ws_upstream,
};
use tokio::net::TcpListener;

use crate::mapper::{Mapper, SessionConfig};

/// What every connection is bridged to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShimConfig {
    /// The Realtime server's WebSocket url, such as `ws://127.0.0.1:8080/v1/realtime`; loopback only.
    pub upstream: String,
    /// What the session's `session.update` asks for.
    pub session: SessionConfig,
    /// Speak the typed binary frames of [`stt_shim_wire::worker_protocol`] with a client that offers them.
    pub worker_protocol: bool,
}

impl ShimConfig {
    /// A config for `upstream`, refused unless it is a `ws://` url on a loopback host: the shim forwards raw room
    /// audio, which stays on this machine. A server elsewhere is reached through a tunnel.
    ///
    /// # Errors
    /// The url is not `ws://` or its host is not loopback.
    pub fn new(upstream: &str, session: SessionConfig) -> Result<Self> {
        check_ws_upstream(upstream)?;
        Ok(Self {
            upstream: upstream.to_string(),
            session,
            worker_protocol: false,
        })
    }
}

/// Accepts the gateway's connections on `listener` until it fails, bridging each one in its own task.
///
/// # Errors
/// Accepting on the listener failed.
pub async fn serve(listener: TcpListener, config: ShimConfig) -> Result<()> {
    let carrier_config = CarrierConfig::new(
        "vulpine-realtime-stt",
        "the realtime server",
        &config.upstream,
    )?
    .with_worker_protocol(config.worker_protocol);
    let session = config.session;
    carrier::serve(listener, carrier_config, move || {
        Mapper::new(session.clone())
    })
    .await
}
