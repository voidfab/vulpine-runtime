// Copyright (c) The Vulpine authors. Licensed under MIT OR Apache-2.0 (see the
// workspace `license` field).
//
// SentencePiece vocabulary for the FluidInference parakeet-tdt-0.6b-v3 CoreML
// bundle, plus detokenisation.
//
// The file format was read off the bundle's own
// `parakeet_vocab.json`, and the blank convention off the models' `model.mil`
// (the joint's final `linear` is [8198, 640], sliced into 8193 token logits +
// 5 duration logits; the decoder's embedding is [8193, 640]).

use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};

/// Maximum `parakeet_vocab.json` file size (16 MiB).
pub const MAX_VOCAB_BYTES: usize = 16 * 1024 * 1024;
/// Maximum vocabulary entries accepted by [`Vocab::from_map`].
pub const MAX_VOCAB_ENTRIES: usize = 262_144;
/// Maximum byte length of a detokenised transcript string (1 MiB).
pub const MAX_TRANSCRIPT_BYTES: usize = 1024 * 1024;

/// The vocabulary, indexed by token id.
#[derive(Debug, Clone)]
pub struct Vocab {
    pieces: Vec<String>,
    blank_id: u32,
}

#[cfg(unix)]
const OPEN_FLAGS: i32 = libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC;

impl Vocab {
    /// Parse the bundle's `parakeet_vocab.json`: a flat object mapping the
    /// decimal token id to its SentencePiece piece,
    /// `{"0": "<unk>", "1": "<|nospeech|>", ...}`.
    pub fn load(path: &Path) -> Result<Self> {
        let mut opts = std::fs::OpenOptions::new();
        opts.read(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.custom_flags(OPEN_FLAGS);
        }
        let file = opts
            .open(path)
            .with_context(|| format!("reading vocab {}", path.display()))?;
        let meta = file
            .metadata()
            .with_context(|| format!("stat vocab {}", path.display()))?;
        if !meta.file_type().is_file() {
            bail!("vocab {} is not a regular file", path.display());
        }
        if meta.len() > MAX_VOCAB_BYTES as u64 {
            bail!(
                "vocab {} exceeds {MAX_VOCAB_BYTES}-byte limit",
                path.display()
            );
        }
        let mut raw = String::new();
        file.take(MAX_VOCAB_BYTES.saturating_add(1) as u64)
            .read_to_string(&mut raw)
            .with_context(|| format!("reading vocab {}", path.display()))?;
        if raw.len() > MAX_VOCAB_BYTES {
            bail!(
                "vocab {} exceeds {MAX_VOCAB_BYTES}-byte limit",
                path.display()
            );
        }
        let map: BTreeMap<String, String> =
            serde_json::from_str(&raw).with_context(|| format!("parsing {}", path.display()))?;
        Self::from_map(map)
    }

    pub fn from_map(map: BTreeMap<String, String>) -> Result<Self> {
        if map.len() > MAX_VOCAB_ENTRIES {
            bail!(
                "vocabulary has {} entries, exceeding the {MAX_VOCAB_ENTRIES}-entry limit",
                map.len()
            );
        }
        let mut pieces: Vec<Option<String>> = vec![None; map.len()];
        for (k, v) in map {
            let id: usize = k
                .parse()
                .with_context(|| format!("vocab key {k:?} is not an id"))?;
            if id >= pieces.len() || k != id.to_string() {
                return Err(anyhow!(
                    "vocab id {id} is out of range for a {}-entry vocabulary (ids must be contiguous from 0)",
                    pieces.len()
                ));
            }
            if pieces[id].replace(v).is_some() {
                return Err(anyhow!("duplicate vocab id {id}"));
            }
        }
        let pieces: Vec<String> = pieces
            .into_iter()
            .enumerate()
            .map(|(id, slot)| {
                slot.ok_or_else(|| anyhow!("missing vocab id {id} (ids must be contiguous from 0)"))
            })
            .collect::<Result<_>>()?;
        let blank_id = u32::try_from(pieces.len())
            .map_err(|_out_of_range| anyhow!("vocabulary exceeds u32::MAX entries"))?;
        Ok(Self { pieces, blank_id })
    }

    pub fn len(&self) -> usize {
        self.pieces.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pieces.is_empty()
    }

    /// Index of the blank token in the joint's token logits.
    pub fn blank_id(&self) -> u32 {
        self.blank_id
    }

    pub fn piece(&self, id: u32) -> Option<&str> {
        self.pieces.get(id as usize).map(String::as_str)
    }

    /// All real vocabulary pieces indexed by token id (`0..self.len()`, excluding the trailing blank).
    pub fn pieces(&self) -> &[String] {
        &self.pieces
    }

    /// Number of token logits the joint must produce for this vocabulary
    /// (every real token plus the blank).
    pub fn joint_token_logits(&self) -> usize {
        self.pieces.len().saturating_add(1)
    }
}

/// Turn one SentencePiece piece into its surface text.
///
/// Two conventions appear in parakeet exports: the classic SentencePiece
/// U+2581 LOWER ONE EIGHTH BLOCK word-boundary marker, and — in the v3 bundle
/// — a plain leading ASCII space. Handling both keeps the crate honest against
/// either vocabulary file.
pub fn detokenise_piece(piece: &str) -> String {
    piece.replace('\u{2581}', " ")
}

/// Truncate `s` to at most `max_bytes` on a valid UTF-8 character boundary.
pub fn truncate_utf8(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// Join pieces into a transcript (bounded to [`MAX_TRANSCRIPT_BYTES`] on a UTF-8 boundary).
pub fn detokenise<'a, I: IntoIterator<Item = &'a str>>(pieces: I) -> String {
    let mut s = String::new();
    for p in pieces {
        let piece = detokenise_piece(p);
        let remaining = MAX_TRANSCRIPT_BYTES.saturating_sub(s.len());
        if remaining == 0 {
            break;
        }
        s.push_str(truncate_utf8(&piece, remaining));
    }
    s.trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    #[test]
    fn blank_is_the_slot_past_the_last_vocab_entry() {
        let v = Vocab::from_map(map(&[("0", "<unk>"), ("1", " a"), ("2", "b")])).unwrap();
        assert_eq!(v.len(), 3);
        // NOT 2 — `len - 1` would make "b" the blank.
        assert_eq!(v.blank_id(), 3);
        assert_eq!(v.joint_token_logits(), 4);
        assert_eq!(v.piece(2), Some("b"));
        assert_eq!(v.piece(3), None);
    }

    #[test]
    fn ids_must_be_contiguous_from_zero() {
        let err = Vocab::from_map(map(&[("0", "a"), ("5", "b")])).unwrap_err();
        assert!(err.to_string().contains("out of range"));
    }

    #[test]
    fn ascii_space_pieces_join_verbatim() {
        // The v3 convention: word boundaries are already ASCII spaces.
        let text = detokenise([" Radio", " che", "ck", " good", "."]);
        assert_eq!(text, "Radio check good.");
    }

    #[test]
    fn u2581_pieces_become_spaces() {
        // The classic SentencePiece convention.
        let text = detokenise(["\u{2581}Radio", "\u{2581}che", "ck", "\u{2581}good", "."]);
        assert_eq!(text, "Radio check good.");
    }

    #[test]
    fn detokenise_trims_only_the_ends() {
        assert_eq!(
            detokenise([" It", "'", "s", " ", "7", "-", "31"]),
            "It's 7-31"
        );
    }

    #[test]
    fn mixed_conventions_survive() {
        assert_eq!(detokenise(["\u{2581}a", " b", "c"]), "a bc");
    }

    #[test]
    fn empty_input_is_empty_text() {
        assert_eq!(detokenise(std::iter::empty::<&str>()), "");
    }
}
