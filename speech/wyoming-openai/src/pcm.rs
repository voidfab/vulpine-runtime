//! Whole 16-bit samples per `audio-chunk` and streaming RIFF/WAVE header stripping for PCM concatenation.
//!
//! HTTP chunk boundaries are the server's, and a `Content-Length` body arrives in whatever pieces the socket gives.
//! Neither promises to end on a sample boundary, while a Wyoming `audio-chunk` of `width: 2` must hold whole samples.

use anyhow::{bail, Result};

/// Maximum bytes of RIFF/WAVE headers accepted before the `data` chunk.
pub const WAV_HEADER_MAX_BYTES: usize = 64 * 1024;

const WAVE_FORMAT_PCM: u16 = 1;
const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;
const KSDATAFORMAT_SUBTYPE_PCM_TAIL: [u8; 14] = [
    0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

/// Returns `true` when `media` is a lowercased WAV media type whose body carries a RIFF/WAVE header.
#[must_use]
pub fn is_wav_media_type(media: &str) -> bool {
    matches!(
        media,
        "audio/wav" | "audio/x-wav" | "audio/wave" | "audio/vnd.wave"
    )
}

#[derive(Debug, Clone)]
enum WavState {
    Header {
        buf: Vec<u8>,
        saw_riff: bool,
        saw_fmt: bool,
        skip_remaining: usize,
        header_bytes: usize,
    },
    Data {
        remaining: Option<usize>,
    },
}

/// Streaming RIFF/WAVE header validator and stripper: verifies mono 16-bit PCM at `expected_rate` and emits raw PCM.
#[derive(Debug, Clone)]
pub struct WavStripper {
    expected_rate: u32,
    state: WavState,
}

impl WavStripper {
    /// Creates a stripper expecting 16-bit mono PCM at `expected_rate` Hz.
    #[must_use]
    pub fn new(expected_rate: u32) -> Self {
        Self {
            expected_rate,
            state: WavState::Header {
                buf: Vec::new(),
                saw_riff: false,
                saw_fmt: false,
                skip_remaining: 0,
                header_bytes: 0,
            },
        }
    }

    /// Returns `true` once the RIFF/WAVE header and `fmt ` chunk have been validated and the `data` payload reached.
    #[must_use]
    pub fn is_ready(&self) -> bool {
        matches!(self.state, WavState::Data { .. })
    }

    /// Consumes the next body piece and returns any raw PCM bytes from the `data` chunk.
    ///
    /// # Errors
    /// The RIFF/WAVE header is malformed, exceeds [`WAV_HEADER_MAX_BYTES`], or mismatches mono 16-bit PCM at
    /// `expected_rate`.
    pub fn push(&mut self, piece: &[u8]) -> Result<Vec<u8>> {
        match &mut self.state {
            WavState::Data { remaining } => Ok(take_data(piece, remaining)),
            WavState::Header {
                buf,
                saw_riff,
                saw_fmt,
                skip_remaining,
                header_bytes,
            } => {
                buf.extend_from_slice(piece);
                loop {
                    if *skip_remaining > 0 {
                        let drop_n = (*skip_remaining).min(buf.len());
                        buf.drain(..drop_n);
                        *skip_remaining -= drop_n;
                        if *skip_remaining > 0 {
                            return Ok(Vec::new());
                        }
                    }
                    if !*saw_riff {
                        if buf.len() < 12 {
                            if header_bytes.saturating_add(buf.len()) > WAV_HEADER_MAX_BYTES {
                                bail!("WAV header exceeds {WAV_HEADER_MAX_BYTES} bytes");
                            }
                            return Ok(Vec::new());
                        }
                        if &buf[0..4] != b"RIFF" || &buf[8..12] != b"WAVE" {
                            bail!("WAV body does not start with RIFF/WAVE");
                        }
                        buf.drain(..12);
                        *header_bytes = header_bytes.saturating_add(12);
                        *saw_riff = true;
                    }
                    if buf.len() < 8 {
                        if header_bytes.saturating_add(buf.len()) > WAV_HEADER_MAX_BYTES {
                            bail!("WAV header exceeds {WAV_HEADER_MAX_BYTES} bytes");
                        }
                        return Ok(Vec::new());
                    }
                    let id = [buf[0], buf[1], buf[2], buf[3]];
                    let size = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
                    let size_usize = usize::try_from(size).unwrap_or(usize::MAX);
                    if &id == b"data" {
                        if !*saw_fmt {
                            bail!("WAV data chunk appeared before fmt chunk");
                        }
                        buf.drain(..8);
                        let mut remaining = (size != 0 && size != u32::MAX).then_some(size_usize);
                        let out = take_data(buf, &mut remaining);
                        self.state = WavState::Data { remaining };
                        return Ok(out);
                    }
                    let padded = size_usize.saturating_add(size_usize & 1);
                    let next_total = header_bytes.saturating_add(8).saturating_add(padded);
                    if next_total > WAV_HEADER_MAX_BYTES {
                        bail!("WAV header exceeds {WAV_HEADER_MAX_BYTES} bytes");
                    }
                    if &id == b"fmt " {
                        if size_usize < 16 {
                            bail!("WAV fmt chunk is shorter than 16 bytes");
                        }
                        if buf.len() < 8 + padded {
                            return Ok(Vec::new());
                        }
                        validate_wav_fmt(&buf[8..8 + size_usize], self.expected_rate)?;
                        buf.drain(..8 + padded);
                        *header_bytes = next_total;
                        *saw_fmt = true;
                        continue;
                    }
                    buf.drain(..8);
                    *header_bytes = next_total;
                    *skip_remaining = padded;
                }
            }
        }
    }

    /// Confirms the WAV stream reached its `data` chunk before EOF.
    ///
    /// # Errors
    /// The response ended before a complete RIFF/WAVE header and `data` chunk arrived.
    pub fn finish(&self) -> Result<()> {
        if !self.is_ready() {
            bail!("WAV response ended before a complete header and data chunk");
        }
        Ok(())
    }
}

fn take_data(piece: &[u8], remaining: &mut Option<usize>) -> Vec<u8> {
    match remaining {
        Some(left) => {
            let take = piece.len().min(*left);
            *left -= take;
            piece[..take].to_vec()
        }
        None => piece.to_vec(),
    }
}

fn validate_wav_fmt(fmt: &[u8], expected_rate: u32) -> Result<()> {
    let audio_format = u16::from_le_bytes([fmt[0], fmt[1]]);
    let channels = u16::from_le_bytes([fmt[2], fmt[3]]);
    let sample_rate = u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]);
    let bits_per_sample = u16::from_le_bytes([fmt[14], fmt[15]]);
    let is_pcm = audio_format == WAVE_FORMAT_PCM
        || (audio_format == WAVE_FORMAT_EXTENSIBLE
            && fmt.len() >= 40
            && u16::from_le_bytes([fmt[24], fmt[25]]) == WAVE_FORMAT_PCM
            && fmt[26..40] == KSDATAFORMAT_SUBTYPE_PCM_TAIL);
    if !is_pcm {
        bail!("WAV audio format {audio_format} is not PCM");
    }
    if channels != 1 {
        bail!("WAV has {channels} channels, expected 1 (mono)");
    }
    if bits_per_sample != 16 {
        bail!("WAV is {bits_per_sample}-bit, expected 16-bit");
    }
    if sample_rate != expected_rate {
        bail!("WAV sample rate {sample_rate} Hz does not match configured {expected_rate} Hz");
    }
    Ok(())
}

/// Splits body pieces into even-length runs of bytes, carrying a trailing odd byte to the next piece.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EvenBytes {
    carry: Option<u8>,
}

impl EvenBytes {
    /// A splitter with nothing carried.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The whole samples `piece` completes, with any byte carried from the last piece first; empty when the carried
    /// byte and `piece` still make less than one sample.
    #[must_use]
    pub fn push(&mut self, piece: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(piece.len().saturating_add(1));
        out.extend(self.carry.take());
        out.extend_from_slice(piece);
        if out.len() % 2 == 1 {
            self.carry = out.pop();
        }
        out
    }

    /// The byte still carried at the end of the body: a half sample a well-formed stream never leaves.
    #[must_use]
    pub fn finish(self) -> Option<u8> {
        self.carry
    }
}

#[cfg(test)]
mod tests {
    use super::{is_wav_media_type, EvenBytes, WavStripper};

    fn make_wav(rate: u32, channels: u16, bits: u16, pcm: &[u8]) -> Vec<u8> {
        let byte_rate = rate * u32::from(channels) * u32::from(bits / 8);
        let block_align = channels * (bits / 8);
        let riff_size = u32::try_from(36 + pcm.len()).unwrap();
        let data_size = u32::try_from(pcm.len()).unwrap();
        let mut out = Vec::with_capacity(44 + pcm.len());
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&riff_size.to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16_u32.to_le_bytes());
        out.extend_from_slice(&1_u16.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&rate.to_le_bytes());
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&block_align.to_le_bytes());
        out.extend_from_slice(&bits.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_size.to_le_bytes());
        out.extend_from_slice(pcm);
        out
    }

    #[test]
    fn wav_stripper_validates_and_streams_split_headers_without_trailing_chunks() {
        assert!(is_wav_media_type("audio/wav"));
        assert!(is_wav_media_type("audio/x-wav"));
        assert!(!is_wav_media_type("audio/pcm"));

        let mut wav = make_wav(24_000, 1, 16, b"ABCDEF");
        wav.extend_from_slice(b"LIST\x04\x00\x00\x00INFO");
        let mut stripper = WavStripper::new(24_000);
        let mut got = Vec::new();
        for piece in wav.chunks(7) {
            got.extend_from_slice(&stripper.push(piece).unwrap());
        }
        stripper.finish().unwrap();
        assert_eq!(got, b"ABCDEF");

        let wrong_rate = make_wav(16_000, 1, 16, b"ABCD");
        assert!(WavStripper::new(24_000).push(&wrong_rate).is_err());
        let stereo = make_wav(24_000, 2, 16, b"ABCD");
        assert!(WavStripper::new(24_000).push(&stereo).is_err());
    }

    #[test]
    fn odd_pieces_carry_one_byte_forward_and_keep_every_byte_in_order() {
        let mut even = EvenBytes::new();
        let pieces: [&[u8]; 4] = [b"abc", b"d", b"efghi", b"j"];
        let out: Vec<Vec<u8>> = pieces.iter().map(|piece| even.push(piece)).collect();
        assert_eq!(
            out,
            [
                b"ab".to_vec(),
                b"cd".to_vec(),
                b"efgh".to_vec(),
                b"ij".to_vec()
            ]
        );
        assert_eq!(even.finish(), None);
    }

    #[test]
    fn a_single_odd_byte_waits_and_a_stray_one_is_reported() {
        let mut even = EvenBytes::new();
        assert!(even.push(b"a").is_empty());
        assert_eq!(even.push(b"bc"), b"ab".to_vec());
        assert_eq!(even.finish(), Some(b'c'));
    }
}
