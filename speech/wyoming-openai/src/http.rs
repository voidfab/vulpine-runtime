//! A loopback HTTP/1.1 client for the speech server: one request per connection (`Connection: close`), and a body
//! handed back piece by piece as it lands, one HTTP chunk at a time when the body is chunked.
//!
//! Hand-written: the server is on this machine and plain `http://`, and a chunk boundary is the server's own flush
//! (qwentts.cpp writes one per codec flush), which a general client would hide.

use std::time::Duration;

use anyhow::{bail, Context as _, Result};
use stt_shim_wire::loopback::parse_http_upstream;
use tokio::{
    io::{AsyncBufReadExt as _, AsyncRead, AsyncReadExt as _, AsyncWriteExt as _, BufReader},
    net::TcpStream,
    time::timeout,
};

/// How long the speech server may take to accept the connection.
pub const CONNECT_TIMEOUT: Duration = Duration::from_secs(2);
/// How long writing a POST request head and body to the loopback speech server may take.
pub const REQUEST_WRITE_TIMEOUT: Duration = Duration::from_secs(10);
/// The most one body piece carries; a longer HTTP chunk is handed back in pieces of this size (a qwentts.cpp chunk
/// is at most eight 80 ms codec frames, 30,720 bytes).
pub const PIECE_MAX_BYTES: usize = 256 * 1024;
/// The response head, and any one chunk-size or trailer line, must fit in this.
const HEAD_MAX_BYTES: usize = 64 * 1024;
/// Maximum HTTP response headers accepted in one response head.
const MAX_RESPONSE_HEADERS: usize = 128;
/// Maximum HTTP chunked trailers accepted after the zero-length chunk.
const MAX_TRAILER_HEADERS: usize = 128;

/// Where the speech server listens: a loopback `http://` base url such as `http://127.0.0.1:8080`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Upstream {
    host: String,
    port: u16,
    base_path: String,
}

impl Upstream {
    /// Parses `url`, refused unless it is `http://` on a loopback host (`localhost`, `127.0.0.0/8` or `[::1]`): the
    /// shim sends a session's reply text, which stays on this machine.
    ///
    /// # Errors
    /// The url is not `http://`, has no host, a bad port, or a host that is not loopback.
    pub fn parse(url: &str) -> Result<Self> {
        let parsed = parse_http_upstream(url)?;
        Ok(Self {
            host: parsed.host.to_string(),
            port: parsed.port.unwrap_or(80),
            base_path: parsed
                .path_and_query
                .split('?')
                .next()
                .unwrap_or("")
                .trim_end_matches('/')
                .to_string(),
        })
    }

    /// The `Host` header: the host as dialled and always the port (preowned refuses a `Host` whose port is not its
    /// own `--port`).
    fn host_header(&self) -> String {
        if self.host.contains(':') {
            format!("[{}]:{}", self.host, self.port)
        } else {
            format!("{}:{}", self.host, self.port)
        }
    }

    /// The url the shim was given, for logs.
    #[must_use]
    pub fn display(&self) -> String {
        format!("http://{}{}", self.host_header(), self.base_path)
    }

    /// POSTs `body` as JSON to `path` under the base url with `Accept: audio/pcm` and reads the response head.
    ///
    /// # Errors
    /// The path is invalid, the server cannot be reached within [`CONNECT_TIMEOUT`], the write fails, or the
    /// response head is malformed or never ends.
    pub async fn post_json(&self, path: &str, body: &[u8]) -> Result<Response<TcpStream>> {
        let default_accept = [String::from("audio/pcm")];
        self.post_json_accepting(path, &default_accept, body).await
    }

    /// POSTs `body` as JSON to `path` under the base url with an `Accept` header carrying `accept`, and reads the
    /// response head.
    ///
    /// # Errors
    /// The path or media types are invalid, the server cannot be reached within [`CONNECT_TIMEOUT`], the write
    /// fails, or the response head is malformed or never ends.
    pub async fn post_json_accepting(
        &self,
        path: &str,
        accept: &[String],
        body: &[u8],
    ) -> Result<Response<TcpStream>> {
        let path = crate::config::validate_upstream_path(path)?;
        let accept_header = crate::config::format_accept_header(accept)?;
        let mut stream = timeout(
            CONNECT_TIMEOUT,
            TcpStream::connect((self.host.as_str(), self.port)),
        )
        .await
        .with_context(|| format!("the speech server did not accept within {CONNECT_TIMEOUT:?}"))?
        .with_context(|| format!("the speech server at {} is unreachable", self.display()))?;
        stream.set_nodelay(true)?;
        let head = format!(
            "POST {}{path} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\
             Accept: {accept_header}\r\nAccept-Encoding: identity\r\nConnection: close\r\n\r\n",
            self.base_path,
            self.host_header(),
            body.len()
        );
        timeout(REQUEST_WRITE_TIMEOUT, async {
            stream.write_all(head.as_bytes()).await?;
            stream.write_all(body).await?;
            stream.flush().await?;
            Ok::<(), std::io::Error>(())
        })
        .await
        .with_context(|| {
            format!("writing to the speech server timed out after {REQUEST_WRITE_TIMEOUT:?}")
        })??;
        Response::read_head(BufReader::new(stream)).await
    }
}

/// How the body's end is known.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Body {
    /// `Content-Length`: this many bytes are left.
    Length(usize),
    /// `Transfer-Encoding: chunked`: this many bytes of the current chunk are left; `done` after the last chunk.
    Chunked { left: usize, done: bool },
    /// Neither: the body ends when the server closes.
    UntilClose,
}

/// An open response: its status, its `Content-Type`, and a body read piece by piece.
#[derive(Debug)]
pub struct Response<S> {
    /// The status code.
    pub status: u16,
    /// The `Content-Type`, lowercased, parameters dropped.
    pub content_type: Option<String>,
    reader: BufReader<S>,
    body: Body,
}

fn has_bad_ctl(bytes: &[u8]) -> bool {
    bytes
        .iter()
        .any(|&b| b == 0 || (b < 0x20 && b != b'\t') || b == 0x7f)
}

fn valid_header_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| (0x21..=0x7e).contains(&b) && b != b':')
}

async fn read_line<S: AsyncRead + Unpin>(reader: &mut BufReader<S>) -> Result<(String, usize)> {
    let mut line = Vec::new();
    let read = (&mut *reader)
        .take(u64::try_from(HEAD_MAX_BYTES).unwrap_or(u64::MAX))
        .read_until(b'\n', &mut line)
        .await?;
    if read == 0 || !line.ends_with(b"\n") {
        bail!("the speech server closed the connection inside a response head or chunk line");
    }
    line.pop();
    if line.last() == Some(&b'\r') {
        line.pop();
    }
    if has_bad_ctl(&line) {
        bail!("response line contains control characters");
    }
    Ok((String::from_utf8_lossy(&line).into_owned(), read))
}

impl<S: AsyncRead + Unpin> Response<S> {
    /// Reads the status line and headers from `reader`.
    ///
    /// # Errors
    /// A short read, a malformed status line, or a head over 64 KiB.
    pub async fn read_head(mut reader: BufReader<S>) -> Result<Self> {
        let (status_line, mut head_bytes) = read_line(&mut reader).await?;
        let mut status_parts = status_line.split_whitespace();
        let version = status_parts.next().unwrap_or("");
        if !matches!(version, "HTTP/1.0" | "HTTP/1.1") {
            bail!("malformed status line {status_line:?}");
        }
        let status = status_parts
            .next()
            .filter(|code| code.len() == 3 && code.bytes().all(|b| b.is_ascii_digit()))
            .and_then(|code| code.parse::<u16>().ok())
            .filter(|code| (100..=599).contains(code))
            .with_context(|| format!("malformed status line {status_line:?}"))?;
        let mut length = None;
        let mut chunked = false;
        let mut saw_te = false;
        let mut content_type = None;
        let mut header_count = 0usize;
        loop {
            let (line, raw_len) = read_line(&mut reader).await?;
            head_bytes = head_bytes.saturating_add(raw_len);
            if head_bytes > HEAD_MAX_BYTES {
                bail!("the response head is over {HEAD_MAX_BYTES} bytes");
            }
            if line.is_empty() {
                break;
            }
            if header_count >= MAX_RESPONSE_HEADERS {
                bail!("the response head has more than {MAX_RESPONSE_HEADERS} headers");
            }
            header_count += 1;
            let Some((name, value)) = line.split_once(':') else {
                bail!("malformed response header {line:?}");
            };
            if !valid_header_name(name) {
                bail!("invalid response header name {name:?}");
            }
            let value = value.trim();
            if name.eq_ignore_ascii_case("content-length") {
                if value.is_empty() || !value.bytes().all(|b| b.is_ascii_digit()) {
                    bail!("malformed Content-Length {value:?}");
                }
                let parsed = value
                    .parse::<usize>()
                    .with_context(|| format!("malformed Content-Length {value:?}"))?;
                if let Some(prev) = length {
                    if prev != parsed {
                        bail!("conflicting Content-Length headers ({prev} vs {parsed})");
                    }
                }
                length = Some(parsed);
            } else if name.eq_ignore_ascii_case("transfer-encoding") {
                if saw_te {
                    bail!("duplicate Transfer-Encoding header");
                }
                saw_te = true;
                let codings: Vec<&str> = value
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .collect();
                if codings.is_empty()
                    || !codings.iter().all(|c| {
                        c.eq_ignore_ascii_case("chunked") || c.eq_ignore_ascii_case("identity")
                    })
                    || !codings
                        .last()
                        .is_some_and(|c| c.eq_ignore_ascii_case("chunked"))
                {
                    bail!("unsupported Transfer-Encoding {value:?}");
                }
                chunked = true;
            } else if name.eq_ignore_ascii_case("content-type") {
                let media = value.split(';').next().unwrap_or("").trim();
                content_type = Some(media.to_ascii_lowercase());
            }
        }
        if saw_te && length.is_some() {
            bail!("ambiguous response with both Transfer-Encoding and Content-Length");
        }
        let body = if chunked {
            Body::Chunked {
                left: 0,
                done: false,
            }
        } else if let Some(length) = length {
            Body::Length(length)
        } else {
            Body::UntilClose
        };
        Ok(Self {
            status,
            content_type,
            reader,
            body,
        })
    }

    /// The next piece of body, or `None` at its end. A chunked body gives one HTTP chunk per piece (split only past
    /// [`PIECE_MAX_BYTES`]) as soon as the whole chunk has landed; any other body gives whatever has landed, up to
    /// [`PIECE_MAX_BYTES`].
    ///
    /// # Errors
    /// The connection closed inside a chunk or before `Content-Length` bytes, or a chunk line is malformed: a
    /// stream the server cut short is an error, never a clean end (qwentts.cpp closes without the last chunk when
    /// synthesis fails mid-stream).
    pub async fn next_piece(&mut self) -> Result<Option<Vec<u8>>> {
        match self.body {
            Body::Length(0) | Body::Chunked { done: true, .. } => Ok(None),
            Body::Length(left) => {
                let piece = self.read_some(left.min(PIECE_MAX_BYTES)).await?;
                if piece.is_empty() {
                    bail!(
                        "the speech server closed the connection with {left} body bytes still owed"
                    );
                }
                self.body = Body::Length(left - piece.len());
                Ok(Some(piece))
            }
            Body::UntilClose => {
                let piece = self.read_some(PIECE_MAX_BYTES).await?;
                Ok((!piece.is_empty()).then_some(piece))
            }
            Body::Chunked { left, .. } => {
                let left = if left == 0 {
                    let (size_line, _) = read_line(&mut self.reader).await?;
                    let size = size_line.split(';').next().unwrap_or("").trim();
                    if size.is_empty() || !size.bytes().all(|b| b.is_ascii_hexdigit()) {
                        bail!("malformed chunk size {size_line:?}");
                    }
                    let size = usize::from_str_radix(size, 16)
                        .with_context(|| format!("malformed chunk size {size_line:?}"))?;
                    if size == 0 {
                        // Trailers, if any, end with an empty line and share the head byte budget.
                        let mut trailer_bytes = 0usize;
                        let mut trailer_count = 0usize;
                        loop {
                            let (line, raw_len) = read_line(&mut self.reader).await?;
                            trailer_bytes = trailer_bytes.saturating_add(raw_len);
                            if trailer_bytes > HEAD_MAX_BYTES {
                                bail!("chunked trailers are over {HEAD_MAX_BYTES} bytes");
                            }
                            if line.is_empty() {
                                break;
                            }
                            if trailer_count >= MAX_TRAILER_HEADERS {
                                bail!("chunked trailers exceed {MAX_TRAILER_HEADERS} lines");
                            }
                            trailer_count += 1;
                            let Some((name, _)) = line.split_once(':') else {
                                bail!("malformed chunked trailer {line:?}");
                            };
                            if !valid_header_name(name) {
                                bail!("invalid chunked trailer name {name:?}");
                            }
                        }
                        self.body = Body::Chunked {
                            left: 0,
                            done: true,
                        };
                        return Ok(None);
                    }
                    size
                } else {
                    left
                };
                let take = left.min(PIECE_MAX_BYTES);
                let mut piece = vec![0; take];
                self.reader
                    .read_exact(&mut piece)
                    .await
                    .context("the speech server closed the connection inside a chunk")?;
                let left = left - take;
                if left == 0 {
                    let mut crlf = [0_u8; 2];
                    self.reader
                        .read_exact(&mut crlf)
                        .await
                        .context("the speech server closed the connection after a chunk")?;
                    if &crlf != b"\r\n" {
                        bail!("a chunk is not followed by CRLF");
                    }
                }
                self.body = Body::Chunked { left, done: false };
                Ok(Some(piece))
            }
        }
    }

    /// The rest of the body, at most `max` bytes (an error answer is small).
    ///
    /// # Errors
    /// As [`Response::next_piece`].
    pub async fn read_bounded(&mut self, max: usize) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        while out.len() < max {
            let Some(piece) = self.next_piece().await? else {
                break;
            };
            let need = max - out.len();
            out.extend_from_slice(&piece[..piece.len().min(need)]);
        }
        Ok(out)
    }

    async fn read_some(&mut self, want: usize) -> Result<Vec<u8>> {
        let mut piece = vec![0; want];
        let read = self.reader.read(&mut piece).await?;
        piece.truncate(read);
        Ok(piece)
    }
}
