//! Upstream route path and accepted media-type configuration for `vulpine-openai-speech`.

#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt as _;
use std::{fs::OpenOptions, io::Read as _, path::Path};

use anyhow::{bail, Context as _, Result};

/// The default OpenAI speech route under the upstream's base url.
pub const DEFAULT_UPSTREAM_PATH: &str = "/v1/audio/speech";
/// The default response media types accepted as raw PCM.
pub const DEFAULT_ACCEPTED_MEDIA_TYPES: &[&str] =
    &["audio/pcm", "audio/l16", "application/octet-stream"];
/// Maximum byte length of a configured upstream route path.
pub const UPSTREAM_PATH_MAX_BYTES: usize = 256;
/// Maximum number of accepted media types per entry.
pub const ACCEPTED_MEDIA_TYPES_MAX: usize = 16;
/// Maximum byte length of one media type (`type/subtype`).
pub const MEDIA_TYPE_MAX_BYTES: usize = 128;
/// Maximum size of a `hardpoint.toml` file read by the shim.
pub const HARDPOINT_MAX_BYTES: u64 = 16 * 1024;

/// Default accepted media types as owned strings.
#[must_use]
pub fn default_accepted_media_types() -> Vec<String> {
    DEFAULT_ACCEPTED_MEDIA_TYPES
        .iter()
        .map(|media| (*media).to_string())
        .collect()
}

/// Validates an upstream route path: must start with `/`, stay within [`UPSTREAM_PATH_MAX_BYTES`], and reject
/// traversal, protocol-relative/scheme injection, CRLF/control/whitespace, query, fragment, backslash, and
/// percent-encoding smuggling.
///
/// # Errors
/// The path breaks any of the route safety rules.
pub fn validate_upstream_path(path: &str) -> Result<String> {
    if !path.starts_with('/') {
        bail!("upstream path {path:?} must start with '/'");
    }
    if path.len() > UPSTREAM_PATH_MAX_BYTES {
        bail!("upstream path is over {UPSTREAM_PATH_MAX_BYTES} bytes");
    }
    if path.starts_with("//") || path.contains("//") {
        bail!("upstream path {path:?} must not contain empty segments or '//'");
    }
    if path.contains("://") {
        bail!("upstream path {path:?} must not contain a URL scheme");
    }
    if path
        .bytes()
        .any(|b| b <= 0x20 || b >= 0x7f || matches!(b, b'?' | b'#' | b'\\' | b'%' | b'@'))
    {
        bail!(
            "upstream path {path:?} contains forbidden characters (whitespace, control, query, fragment, or escape)"
        );
    }
    if path
        .split('/')
        .any(|segment| segment == "." || segment == "..")
    {
        bail!("upstream path {path:?} must not contain '.' or '..' traversal segments");
    }
    Ok(path.to_string())
}

/// Validates one MIME media type (`type/subtype`, no parameters or wildcards) and returns it lowercased.
///
/// # Errors
/// The media type is malformed or contains control characters, whitespace, parameters, or wildcards.
pub fn validate_media_type(media: &str) -> Result<String> {
    if media.is_empty() || media.len() > MEDIA_TYPE_MAX_BYTES {
        bail!("accepted media type {media:?} must be 1 to {MEDIA_TYPE_MAX_BYTES} bytes");
    }
    if media.bytes().any(|b| b <= 0x20 || b >= 0x7f) {
        bail!(
            "accepted media type {media:?} contains control characters, whitespace, or non-ASCII"
        );
    }
    let Some((kind, subtype)) = media.split_once('/') else {
        bail!("accepted media type {media:?} must be of the form type/subtype");
    };
    if subtype.contains('/') {
        bail!("accepted media type {media:?} must contain exactly one '/'");
    }
    if !media_token_ok(kind) || !media_token_ok(subtype) {
        bail!("accepted media type {media:?} has an invalid type or subtype token");
    }
    Ok(format!(
        "{}/{}",
        kind.to_ascii_lowercase(),
        subtype.to_ascii_lowercase()
    ))
}

fn media_token_ok(token: &str) -> bool {
    let bytes = token.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= 64
        && bytes[0].is_ascii_alphanumeric()
        && bytes
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'+' | b'_'))
}

/// Validates a non-empty list of accepted media types, returning them lowercased and deduplicated in order.
///
/// # Errors
/// The list is empty, exceeds [`ACCEPTED_MEDIA_TYPES_MAX`], or contains an invalid media type.
pub fn validate_media_types(types: &[String]) -> Result<Vec<String>> {
    if types.is_empty() {
        bail!("accepted media types must not be empty");
    }
    if types.len() > ACCEPTED_MEDIA_TYPES_MAX {
        bail!("accepted media types may name at most {ACCEPTED_MEDIA_TYPES_MAX} entries");
    }
    let mut out = Vec::with_capacity(types.len());
    for media in types {
        let normalized = validate_media_type(media)?;
        if !out.contains(&normalized) {
            out.push(normalized);
        }
    }
    Ok(out)
}

/// Validates `types` and formats them as an HTTP `Accept` header value.
///
/// # Errors
/// As [`validate_media_types`].
pub fn format_accept_header(types: &[String]) -> Result<String> {
    Ok(validate_media_types(types)?.join(", "))
}

/// `[openai_speech]` settings read from a hardpoint's `hardpoint.toml`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HardpointSpeechConfig {
    /// Optional upstream route path overriding [`DEFAULT_UPSTREAM_PATH`].
    pub upstream_path: Option<String>,
    /// Optional accepted media types overriding [`DEFAULT_ACCEPTED_MEDIA_TYPES`].
    pub accepted_media_types: Option<Vec<String>>,
}

/// Resolves effective `(upstream_path, accepted_media_types)` with precedence:
/// CLI override > hardpoint manifest > defaults.
///
/// # Errors
/// Any selected upstream path or accepted media type fails validation.
pub fn resolve_settings(
    hardpoint: Option<&HardpointSpeechConfig>,
    cli_upstream_path: Option<&str>,
    cli_accept_media: Option<&[String]>,
) -> Result<(String, Vec<String>)> {
    let raw_path = cli_upstream_path
        .or_else(|| hardpoint.and_then(|hp| hp.upstream_path.as_deref()))
        .unwrap_or(DEFAULT_UPSTREAM_PATH);
    let upstream_path = validate_upstream_path(raw_path)?;
    let accepted_media_types = if let Some(cli_types) = cli_accept_media {
        validate_media_types(cli_types)?
    } else if let Some(hp_types) = hardpoint.and_then(|hp| hp.accepted_media_types.as_deref()) {
        validate_media_types(hp_types)?
    } else {
        default_accepted_media_types()
    };
    Ok((upstream_path, accepted_media_types))
}

#[cfg(unix)]
const OPEN_FLAGS: i32 = libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC;

/// Reads and parses `[openai_speech]` from a `hardpoint.toml` file (bounded to [`HARDPOINT_MAX_BYTES`]).
///
/// # Errors
/// The file cannot be read, is a symlink or non-regular file, exceeds [`HARDPOINT_MAX_BYTES`], is not UTF-8, or has
/// an invalid `[openai_speech]` table.
pub fn load_hardpoint_file(path: &Path) -> Result<HardpointSpeechConfig> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    opts.custom_flags(OPEN_FLAGS);
    let file = opts
        .open(path)
        .with_context(|| format!("open hardpoint {}", path.display()))?;
    let meta = file
        .metadata()
        .with_context(|| format!("stat hardpoint {}", path.display()))?;
    if !meta.file_type().is_file() {
        bail!("hardpoint {} is not a regular file", path.display());
    }
    if meta.len() > HARDPOINT_MAX_BYTES {
        bail!(
            "hardpoint {} is over {HARDPOINT_MAX_BYTES} bytes",
            path.display()
        );
    }
    let mut bytes = Vec::new();
    file.take(HARDPOINT_MAX_BYTES.saturating_add(1))
        .read_to_end(&mut bytes)
        .with_context(|| format!("read hardpoint {}", path.display()))?;
    if bytes.len() as u64 > HARDPOINT_MAX_BYTES {
        bail!(
            "hardpoint {} is over {HARDPOINT_MAX_BYTES} bytes",
            path.display()
        );
    }
    let text = String::from_utf8(bytes)
        .with_context(|| format!("hardpoint {} is not valid UTF-8", path.display()))?;
    parse_hardpoint_toml(&text)
        .with_context(|| format!("parse [openai_speech] in {}", path.display()))
}

/// Extracts and validates the optional `[openai_speech]` section from `hardpoint.toml` text.
///
/// # Errors
/// `[openai_speech]` is duplicated, malformed, contains an unknown key, or fails path/media-type validation.
pub fn parse_hardpoint_toml(text: &str) -> Result<HardpointSpeechConfig> {
    let mut config = HardpointSpeechConfig::default();
    let mut in_section = false;
    let mut saw_section = false;
    let mut depth: i32 = 0;
    let mut pending: Option<String> = None;

    for (index, raw_line) in text.lines().enumerate() {
        let line_no = index + 1;
        let stripped = strip_toml_comment(raw_line)
            .with_context(|| format!("line {line_no}: unterminated string"))?;
        let trimmed = stripped.trim();
        if trimmed.is_empty() {
            continue;
        }
        if depth == 0 && trimmed.starts_with('[') && trimmed.ends_with(']') {
            if trimmed.starts_with("[[") && trimmed.ends_with("]]") {
                in_section = false;
                continue;
            }
            let header = trimmed[1..trimmed.len() - 1].trim();
            if header == "openai_speech" {
                if saw_section {
                    bail!("line {line_no}: duplicate [openai_speech] section");
                }
                saw_section = true;
                in_section = true;
            } else {
                in_section = false;
            }
            continue;
        }
        let delta = bracket_delta(trimmed);
        if !in_section {
            depth = depth.saturating_add(delta).max(0);
            continue;
        }
        if let Some(buf) = pending.as_mut() {
            buf.push('\n');
            buf.push_str(trimmed);
            depth = depth.saturating_add(delta);
            if depth < 0 {
                bail!("line {line_no}: unexpected ']' in [openai_speech]");
            }
            if depth == 0 {
                let entry = pending.take().unwrap_or_default();
                apply_section_entry(&mut config, &entry, line_no)?;
            }
        } else if delta > 0 {
            depth = delta;
            pending = Some(trimmed.to_string());
        } else if delta < 0 {
            bail!("line {line_no}: unexpected ']' in [openai_speech]");
        } else {
            apply_section_entry(&mut config, trimmed, line_no)?;
        }
    }
    if pending.is_some() {
        bail!("unterminated array in [openai_speech]");
    }
    Ok(config)
}

fn apply_section_entry(
    config: &mut HardpointSpeechConfig,
    entry: &str,
    line_no: usize,
) -> Result<()> {
    let Some((raw_key, raw_val)) = entry.split_once('=') else {
        bail!("line {line_no}: expected key = value in [openai_speech]");
    };
    let key = raw_key.trim();
    let val = raw_val.trim();
    match key {
        "upstream_path" => {
            if config.upstream_path.is_some() {
                bail!("line {line_no}: duplicate upstream_path in [openai_speech]");
            }
            let raw = parse_toml_string(val)
                .with_context(|| format!("line {line_no}: invalid upstream_path string"))?;
            config.upstream_path = Some(validate_upstream_path(&raw)?);
        }
        "accepted_media_types" => {
            if config.accepted_media_types.is_some() {
                bail!("line {line_no}: duplicate accepted_media_types in [openai_speech]");
            }
            let raw = parse_toml_string_array(val)
                .with_context(|| format!("line {line_no}: invalid accepted_media_types array"))?;
            config.accepted_media_types = Some(validate_media_types(&raw)?);
        }
        other => bail!("line {line_no}: unknown key {other:?} in [openai_speech]"),
    }
    Ok(())
}

fn strip_toml_comment(line: &str) -> Result<&str> {
    let bytes = line.as_bytes();
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    for (idx, &b) in bytes.iter().enumerate() {
        if in_double {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_double = false;
            }
        } else if in_single {
            if b == b'\'' {
                in_single = false;
            }
        } else if b == b'"' {
            in_double = true;
        } else if b == b'\'' {
            in_single = true;
        } else if b == b'#' {
            return Ok(&line[..idx]);
        }
    }
    if in_double || in_single {
        bail!("unterminated string literal");
    }
    Ok(line)
}

fn bracket_delta(s: &str) -> i32 {
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    let mut delta = 0i32;
    for b in s.bytes() {
        if in_double {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_double = false;
            }
        } else if in_single {
            if b == b'\'' {
                in_single = false;
            }
        } else {
            match b {
                b'"' => in_double = true,
                b'\'' => in_single = true,
                b'[' => delta = delta.saturating_add(1),
                b']' => delta = delta.saturating_sub(1),
                _ => {}
            }
        }
    }
    delta
}

fn parse_toml_string(val: &str) -> Result<String> {
    if val.starts_with('"') && val.ends_with('"') && val.len() >= 2 {
        return serde_json::from_str::<String>(val).context("invalid TOML basic string");
    }
    if val.starts_with('\'') && val.ends_with('\'') && val.len() >= 2 {
        let inner = &val[1..val.len() - 1];
        if inner.contains('\'') {
            bail!("unexpected single quote inside literal string");
        }
        return Ok(inner.to_string());
    }
    bail!("expected a quoted string")
}

fn parse_toml_string_array(val: &str) -> Result<Vec<String>> {
    if !val.starts_with('[') || !val.ends_with(']') {
        bail!("expected a TOML array [...]");
    }
    let inner = val[1..val.len() - 1].trim();
    if inner.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    let bytes = inner.as_bytes();
    let mut start = 0usize;
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    for (idx, &b) in bytes.iter().enumerate() {
        if in_double {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_double = false;
            }
        } else if in_single {
            if b == b'\'' {
                in_single = false;
            }
        } else {
            match b {
                b'"' => in_double = true,
                b'\'' => in_single = true,
                b',' => {
                    let elem = inner[start..idx].trim();
                    if elem.is_empty() {
                        bail!("empty element in array");
                    }
                    out.push(parse_toml_string(elem)?);
                    start = idx + 1;
                }
                _ => {}
            }
        }
    }
    if in_double || in_single {
        bail!("unterminated string inside array");
    }
    let tail = inner[start..].trim();
    if !tail.is_empty() {
        out.push(parse_toml_string(tail)?);
    }
    Ok(out)
}
