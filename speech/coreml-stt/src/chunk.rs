// Copyright (c) The Vulpine authors. Licensed under MIT OR Apache-2.0 (see the
// workspace `license` field).
//
// Long-form windowing.
//
// The exported encoder takes a fixed 240 000-sample (15 s at 16 kHz) window,
// so anything longer is cut into overlapping windows and stitched back
// together. The overlap exists so a word straddling a cut is transcribed
// whole by at least one window; the seam rule then keeps exactly one copy.

use crate::TokenSpan;

/// 16 kHz.
pub const SAMPLE_RATE: usize = 16_000;
/// The encoder's fixed window, in samples (15 s).
pub const WINDOW_SAMPLES: usize = 240_000;
/// Overlap between consecutive windows, in samples (1 s).
pub const OVERLAP_SAMPLES: usize = 16_000;

/// One analysis window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Window {
    /// First sample of the window in the source signal.
    pub start_sample: usize,
    /// Number of real samples in it (the rest of the 240 000 is zero padding).
    pub len: usize,
}

impl Window {
    pub fn start_s(&self) -> f32 {
        self.start_sample as f32 / SAMPLE_RATE as f32
    }
}

/// Cut `n_samples` into windows of `window` samples advancing by
/// `window - overlap`. Audio that fits in one window yields exactly one.
pub fn plan_windows(n_samples: usize, window: usize, overlap: usize) -> Vec<Window> {
    assert!(window > overlap, "window must exceed overlap");
    if n_samples <= window {
        return vec![Window {
            start_sample: 0,
            len: n_samples,
        }];
    }
    let hop = window - overlap;
    let mut out = Vec::new();
    let mut start = 0usize;
    loop {
        let len = (n_samples - start).min(window);
        out.push(Window {
            start_sample: start,
            len,
        });
        if start.saturating_add(window) >= n_samples {
            break;
        }
        start += hop;
    }
    out
}

/// Time, in seconds, at which a window takes over from its predecessor.
///
/// The midpoint of the overlap: the earlier window owns audio up to it, the
/// later window owns audio from it on. Splitting the overlap rather than
/// preferring one side keeps a word that straddles the cut whole in whichever
/// window saw more of it.
pub fn seam_time_s(window: &Window, overlap: usize) -> f32 {
    window.start_s() + (overlap as f32 / SAMPLE_RATE as f32) / 2.0
}

/// Append one window's tokens to the running transcript, dropping the
/// duplicates the overlap produced.
///
/// Everything on the wrong side of `seam_s` goes: already-kept tokens that
/// start at or after it (the previous window's less-informed tail), and
/// incoming tokens that start before it (this window's ramp-in).
pub fn merge_at_seam(kept: &mut Vec<TokenSpan>, incoming: Vec<TokenSpan>, seam_s: f32) {
    kept.retain(|t| t.start_s < seam_s);
    kept.extend(incoming.into_iter().filter(|t| t.start_s >= seam_s));
}

/// A matched run of tokens in the overlap may be at most this far apart on
/// the two windows' clocks. The windows time an overlap word ±160 ms apart
/// routinely (a window's first frames have no left context, its last have
/// no right); half the overlap is the far bound of "the same word".
const ALIGN_MAX_SKEW_S: f32 = 0.5;

/// Append one window's tokens to the running transcript, cutting where the
/// two windows AGREE rather than at a clock time.
///
/// The clock seam alone duplicates or destroys a word when the two windows
/// time it ±160 ms apart across the seam:
/// "you can, you can". Here the tail of
/// what is kept and the head of what arrives are aligned by TEXT inside
/// the overlap: the longest common contiguous token run whose clocks agree
/// within [`ALIGN_MAX_SKEW_S`] is the anchor; the kept window supplies
/// everything through its copy of the run, the incoming window everything
/// after its copy. No agreeing run — the windows disagree about the
/// overlap — falls back to [`merge_at_seam`] at the overlap's midpoint.
pub fn merge_aligned(
    kept: &mut Vec<TokenSpan>,
    incoming: Vec<TokenSpan>,
    window: &Window,
    overlap: usize,
) {
    let overlap_start_s = window.start_s();
    let overlap_end_s = overlap_start_s + overlap as f32 / SAMPLE_RATE as f32;
    let seam_s = seam_time_s(window, overlap);
    // Candidate region: kept tokens that start inside the overlap, incoming
    // tokens that start inside it (the incoming window starts at its edge).
    let tail_from = kept.partition_point(|t| t.start_s < overlap_start_s);
    let tail = &kept[tail_from..];
    let head_len = incoming.partition_point(|t| t.start_s < overlap_end_s);
    let head = &incoming[..head_len];
    let Some((ti, hi, run)) = longest_agreeing_run(tail, head) else {
        merge_at_seam(kept, incoming, seam_s);
        return;
    };
    let keep_through = tail_from + ti + run;
    kept.truncate(keep_through);
    kept.extend(incoming.into_iter().skip(hi + run));
}

/// Longest common contiguous run of token texts between `a` and `b` whose
/// start clocks agree within [`ALIGN_MAX_SKEW_S`] on every token; returns
/// `(index in a, index in b, length)`. Ties go to the smaller clock skew.
fn longest_agreeing_run(a: &[TokenSpan], b: &[TokenSpan]) -> Option<(usize, usize, usize)> {
    let mut best: Option<(usize, usize, usize, f32)> = None;
    // dp[i][j] = length of the agreeing run ending at a[i-1], b[j-1]
    let mut prev = vec![0usize; b.len() + 1];
    for i in 1..=a.len() {
        let mut cur = vec![0usize; b.len() + 1];
        for j in 1..=b.len() {
            let (x, y) = (&a[i - 1], &b[j - 1]);
            let skew = (x.start_s - y.start_s).abs();
            if x.text == y.text && skew <= ALIGN_MAX_SKEW_S {
                cur[j] = prev[j - 1] + 1;
                let len = cur[j];
                let better = match best {
                    None => true,
                    Some((_, _, blen, bskew)) => len > blen || (len == blen && skew < bskew),
                };
                if better {
                    best = Some((i - len, j - len, len, skew));
                }
            }
        }
        prev = cur;
    }
    best.map(|(i, j, len, _)| (i, j, len))
}

// ---------------------------------------------------------------------------
// Silence-aligned window starts (behind a flag).
// ---------------------------------------------------------------------------

/// Frame over which energy is measured for the silence search (20 ms).
pub const ENERGY_FRAME_SAMPLES: usize = 320;
/// How far either side of the nominal hop a silence-aligned start may move
/// (2 s). The forward half is additionally bounded by [`MIN_OVERLAP_SAMPLES`].
pub const SILENCE_SEARCH_SAMPLES: usize = 32_000;
/// The smallest overlap a moved window may keep with its predecessor (0.5 s).
pub const MIN_OVERLAP_SAMPLES: usize = 8_000;
/// The deepest frame in the search band must be at most this fraction of the
/// band's median energy to count as a dip; a flat band keeps the nominal hop.
const DIP_RATIO: f32 = 0.5;

impl Window {
    /// One past the last real sample of the window.
    pub fn end_sample(&self) -> usize {
        self.start_sample.saturating_add(self.len)
    }

    pub fn end_s(&self) -> f32 {
        self.end_sample() as f32 / SAMPLE_RATE as f32
    }
}

/// How many samples `next` actually shares with `prev`.
///
/// With a fixed hop this is exactly the nominal overlap; a silence-aligned
/// start moves it, and the merge has to be told the real region or it looks
/// for the agreeing run in the wrong second of audio.
pub fn actual_overlap(prev: &Window, next: &Window) -> usize {
    prev.end_sample().saturating_sub(next.start_sample)
}

/// Mean square energy per `frame`-sample frame; a trailing partial frame is
/// dropped (it can only sit at the very end of the signal, past every hop).
fn frame_energies(pcm: &[f32], frame: usize) -> Vec<f32> {
    pcm.chunks_exact(frame)
        .map(|c| c.iter().map(|x| x * x).sum::<f32>() / frame as f32)
        .collect()
}

/// Start of the next window: lowest-energy 20 ms frame within ±2 s of `nominal`, or `nominal` itself.
fn silence_aligned_start(
    energies: &[f32],
    frame: usize,
    nominal: usize,
    prev_start: usize,
    window: usize,
    n_samples: usize,
) -> usize {
    let lo = nominal
        .saturating_sub(SILENCE_SEARCH_SAMPLES)
        .max(prev_start.saturating_add(frame));
    let cap = prev_start
        .saturating_add(window)
        .saturating_sub(MIN_OVERLAP_SAMPLES);
    let hi = nominal
        .saturating_add(SILENCE_SEARCH_SAMPLES)
        .min(cap)
        .min(n_samples.saturating_sub(frame));
    if hi <= lo {
        return nominal;
    }
    let lo_f = lo.div_ceil(frame);
    let hi_f = (hi / frame).min(energies.len().saturating_sub(1));
    if energies.is_empty() || hi_f <= lo_f {
        return nominal;
    }
    let band = &energies[lo_f..=hi_f];
    if band.iter().any(|e| !e.is_finite()) {
        return nominal;
    }
    let mut best = 0usize;
    for (i, &e) in band.iter().enumerate() {
        let b = band[best];
        let nearer =
            ((lo_f + i) * frame).abs_diff(nominal) < ((lo_f + best) * frame).abs_diff(nominal);
        if e < b || (e == b && nearer) {
            best = i;
        }
    }
    let mut sorted: Vec<f32> = band.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = sorted[sorted.len() / 2];
    if band[best] > DIP_RATIO * median {
        return nominal;
    }
    (lo_f + best) * frame
}

/// Like [`plan_windows`], but each window after the first starts at the
/// quietest 20 ms frame within ±2 s of the nominal hop instead of at the hop
/// itself. The idea is FluidAudio's (`silenceAlignedChunkStarts`) and
/// FluidVad's ("prefer the deepest dip"); the code is ours and shares none of
/// theirs.
///
/// The point is to put the seam where nobody is talking, so neither window
/// has to decode half a word. Window length still never exceeds `window`,
/// consecutive windows still overlap by at least 0.5 s, and a search band
/// with no real dip (the deepest frame is not below half the band's median)
/// falls back to the nominal hop.
pub fn plan_windows_silence_aligned(pcm: &[f32], window: usize, overlap: usize) -> Vec<Window> {
    assert!(window > overlap, "window must exceed overlap");
    assert!(
        overlap >= MIN_OVERLAP_SAMPLES,
        "overlap must leave room for the minimum"
    );
    let n = pcm.len();
    if n <= window {
        return vec![Window {
            start_sample: 0,
            len: n,
        }];
    }
    let hop = window - overlap;
    let energies = frame_energies(pcm, ENERGY_FRAME_SAMPLES);
    let mut out = Vec::new();
    let mut start = 0usize;
    loop {
        let len = (n - start).min(window);
        out.push(Window {
            start_sample: start,
            len,
        });
        if start.saturating_add(window) >= n {
            break;
        }
        start = silence_aligned_start(
            &energies,
            ENERGY_FRAME_SAMPLES,
            start.saturating_add(hop),
            start,
            window,
            n,
        );
    }
    out
}

// ---------------------------------------------------------------------------
// Gap repair.
// ---------------------------------------------------------------------------

/// Inter-token gaps longer than this are candidates for a repair decode.
pub const SEAM_GAP_MIN_S: f32 = 1.5;

/// A token from a repair decode must END inside the gap, and a token
/// within this much of an edge that repeats the neighbouring word is the
/// fresh window's copy of it rather than something new.
const GAP_EDGE_S: f32 = 0.4;

/// How far before the gap's start a repaired phrase's FIRST token may begin.
///
/// The gap's start is the end of the PREVIOUS window's last token before the
/// hole; the fresh window has its own clock for the same audio and routinely
/// times a word ±160 ms off it (the same skew [`ALIGN_MAX_SKEW_S`] exists
/// for). In one 62 s recording the fresh window timed " Fox" a few ms before
/// the gap start, and a strict "wholly inside" filter dropped the leading
/// word of the recovered phrase (` nine radio check.`). Admitting a token
/// that starts within this tolerance — and only if it starts a WORD, so it
/// can never be the tail of the word already in the transcript — restores it
/// while the edge-copy test below still drops a re-decode of the neighbour.
pub const GAP_LEAD_TOLERANCE_S: f32 = 0.25;

/// A hole in the merged transcript: an inter-token gap over the threshold,
/// wherever it sits.
///
/// These are not limited to gaps that straddle a window seam: the one real
/// hole measured on a 62 s recording sat wholly inside
/// window 0 — a blank prediction, not a stitch failure — which a seam
/// filter would miss. [`TranscriptGap::at_seam`] keeps the relation as a label.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TranscriptGap {
    /// Index in the merged token vector where repaired tokens are inserted
    /// (i.e. the index of the token that follows the gap).
    pub at: usize,
    /// End of the token before the gap.
    pub start_s: f32,
    /// Start of the token after the gap.
    pub end_s: f32,
    /// Whether the gap overlaps a window seam region. A LABEL,
    /// never a filter.
    pub at_seam: bool,
    /// Midpoint of the seam region this gap overlaps, when it overlaps one.
    pub seam_s: Option<f32>,
}

impl TranscriptGap {
    pub fn len_s(&self) -> f32 {
        self.end_s - self.start_s
    }

    pub fn mid_s(&self) -> f32 {
        (self.start_s + self.end_s) / 2.0
    }
}

/// The audio each pair of consecutive windows shares, as `(start_s, end_s)`.
pub fn seam_regions(windows: &[Window]) -> Vec<(f32, f32)> {
    windows
        .windows(2)
        .map(|p| (p[1].start_s(), p[0].end_s().min(p[1].end_s())))
        .collect()
}

/// EVERY inter-token gap longer than `min_gap_s`, labelled with whether it
/// overlaps a seam region.
///
/// A gap away from a seam looks like the speaker pausing inside one window's
/// decode, which no re-decode can improve. A measurement said otherwise: the
/// one real hole in a 62 s recording (9.3 s of transcript silence over audible
/// speech) sat wholly inside window 0, which emitted blank over it — a
/// window framed differently decodes it fine. That is a
/// BLANK-PREDICTION failure, and it has nothing to do with the
/// stitch. So every gap over the threshold is a candidate; `at_seam` stays
/// as a label so a report can still split them.
pub fn find_gaps(tokens: &[TokenSpan], windows: &[Window], min_gap_s: f32) -> Vec<TranscriptGap> {
    let regions = seam_regions(windows);
    let mut out = Vec::new();
    for (i, pair) in tokens.windows(2).enumerate() {
        let (start_s, end_s) = (pair[0].end_s, pair[1].start_s);
        let finite = start_s.is_finite() && end_s.is_finite() && min_gap_s.is_finite();
        if !finite || end_s <= start_s || end_s - start_s <= min_gap_s {
            continue;
        }
        let seam_s = regions
            .iter()
            .find(|&&(rs, re)| start_s < re && end_s > rs)
            .map(|&(rs, re)| (rs + re) / 2.0);
        out.push(TranscriptGap {
            at: i + 1,
            start_s,
            end_s,
            at_seam: seam_s.is_some(),
            seam_s,
        });
    }
    out
}

/// A fresh window centred on `gap`, bounded to the audio and to `window`
/// samples — the whole point is that the seam does not exist inside it.
pub fn repair_window(gap: &TranscriptGap, n_samples: usize, window: usize) -> Window {
    let mid = ((gap.mid_s() * SAMPLE_RATE as f32).round().max(0.0) as usize).min(n_samples);
    let start = mid
        .saturating_sub(window / 2)
        .min(n_samples.saturating_sub(window));
    Window {
        start_sample: start,
        len: (n_samples - start).min(window),
    }
}

/// Does this piece begin a word? The vocab's U+2581 boundary marker is
/// already resolved to a leading space, so a piece that starts with one
/// opens a word and a piece that does not continues the previous one.
fn starts_a_word(text: &str) -> bool {
    text.starts_with(' ')
}

/// Does this run of pieces carry any actual content?
///
/// A repair decode that produces nothing but
/// punctuation spliced `standing by..` into the transcript. A splice with no
/// alphanumeric character anywhere is never a recovered phrase.
pub fn has_content(tokens: &[TokenSpan]) -> bool {
    tokens
        .iter()
        .any(|t| t.text.chars().any(char::is_alphanumeric))
}

/// Case-folded, punctuation-stripped form, for comparing one decode's word
/// with another's.
fn normalise_word(text: &str) -> String {
    text.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

/// Index ranges of the whole words in a piece run. A piece that opens with a
/// space starts a word; one that does not continues the previous one (a run
/// that opens mid-word is one leading group).
fn word_ranges(tokens: &[TokenSpan]) -> Vec<std::ops::Range<usize>> {
    let mut out: Vec<std::ops::Range<usize>> = Vec::new();
    for (i, t) in tokens.iter().enumerate() {
        match out.last_mut() {
            Some(last) if !starts_a_word(&t.text) => last.end = i + 1,
            _ => out.push(i..i + 1),
        }
    }
    out
}

/// Tokens of a repair decode that belong to `gap`: ending inside it, starting
/// inside it or within [`GAP_LEAD_TOLERANCE_S`] of its start on a word
/// boundary, and not the fresh window's own copy of the words on either side.
///
/// `before` and `after` are the whole WORDS the merged transcript already has
/// on each side, not single pieces. The reason: one
/// transcript read `... what time is it?`, the piece immediately before the
/// gap was `?`, and the fresh window's re-decode of `it` did not match it, so
/// a stray ` it` spliced in (`what time is it? it Next word`). Comparing the
/// leading and trailing word-groups against the neighbouring words, folded
/// and stripped of punctuation, refuses that.
pub fn tokens_in_gap(
    fresh: &[TokenSpan],
    gap: &TranscriptGap,
    before: &str,
    after: &str,
) -> Vec<TokenSpan> {
    if !gap.start_s.is_finite() || !gap.end_s.is_finite() || gap.end_s < gap.start_s {
        return Vec::new();
    }
    let lead_floor = gap.start_s - GAP_LEAD_TOLERANCE_S;
    let mut inside: Vec<TokenSpan> = fresh
        .iter()
        .filter(|t| {
            t.end_s <= gap.end_s
                && (t.start_s >= gap.start_s || (t.start_s >= lead_floor && starts_a_word(&t.text)))
        })
        .cloned()
        .collect();
    // A splice must START on a word boundary. Anything at the head that
    // continues a word is the tail of the word already in the transcript —
    // once that was the `.` of `the last part.`, which
    // produced `the last part.. Next word`.
    while inside.first().is_some_and(|t| !starts_a_word(&t.text)) {
        inside.remove(0);
    }
    let (before, after) = (normalise_word(before), normalise_word(after));
    // Leading word-groups that repeat the word before the gap, then trailing
    // ones that repeat the word after it. A group of punctuation normalises
    // to the empty string and never matches.
    loop {
        let Some(first) = word_ranges(&inside).first().cloned() else {
            break;
        };
        let word: String = inside[first.clone()]
            .iter()
            .map(|t| t.text.as_str())
            .collect();
        let word = normalise_word(&word);
        if word.is_empty()
            || word != before
            || inside[first.start].start_s - gap.start_s > GAP_EDGE_S
        {
            break;
        }
        inside.drain(first);
    }
    loop {
        let Some(last) = word_ranges(&inside).last().cloned() else {
            break;
        };
        let word: String = inside[last.clone()]
            .iter()
            .map(|t| t.text.as_str())
            .collect();
        let word = normalise_word(&word);
        if word.is_empty() || word != after || gap.end_s - inside[last.end - 1].end_s > GAP_EDGE_S {
            break;
        }
        inside.drain(last);
    }
    inside
}

/// Insert repaired tokens at the gap, keeping timestamps monotonic; refuses non-alphanumeric runs.
pub fn splice_gap(tokens: &mut Vec<TokenSpan>, gap: &TranscriptGap, fresh: &[TokenSpan]) -> usize {
    let ok = gap.start_s.is_finite() && gap.end_s.is_finite() && gap.end_s >= gap.start_s;
    if fresh.is_empty() || gap.at > tokens.len() || !ok || !has_content(fresh) {
        return 0;
    }
    let fin = |x: f32, d: f32| if x.is_finite() { x } else { d };
    let mut cursor = gap.start_s;
    let mut clamped = Vec::with_capacity(fresh.len());
    for t in fresh {
        let start_s = fin(t.start_s, cursor).max(cursor).min(gap.end_s);
        let end_s = fin(t.end_s, start_s).max(start_s).min(gap.end_s);
        cursor = start_s;
        clamped.push(TokenSpan {
            text: t.text.clone(),
            start_s,
            end_s,
            prob: t.prob,
        });
    }
    let n = clamped.len();
    tokens.splice(gap.at..gap.at, clamped);
    n
}

/// A window no longer than this is never split by the zero-token retry (4 s).
pub const ZERO_TOKEN_RETRY_MIN_SAMPLES: usize = 4 * SAMPLE_RATE;

/// Mean-square energy one 20 ms frame must reach for a window to count as
/// speech for the zero-token retry: about -50 dBFS. A crude level gate, not
/// a VAD; the crate has none, and all it has to do is keep a window of
/// digital or room silence from being re-decoded for nothing.
pub const SPEECH_FRAME_ENERGY: f32 = 1e-5;

/// Does any 20 ms frame of `pcm` reach [`SPEECH_FRAME_ENERGY`]?
pub fn has_speech(pcm: &[f32]) -> bool {
    frame_energies(pcm, ENERGY_FRAME_SAMPLES)
        .iter()
        .any(|&e| e.is_finite() && e >= SPEECH_FRAME_ENERGY)
}

/// Decode one window; if it decodes to ZERO tokens although it carries
/// speech, re-decode it as two halves and keep what they read.
///
/// The TDT loop can take a max-duration blank at every frame and walk off
/// the end of a window it should have transcribed; the mel normalisation
/// spans the whole window, so a half is a different framing of the same
/// audio and often decodes. A half longer than
/// [`ZERO_TOKEN_RETRY_MIN_SAMPLES`] that collapses too is split again. The
/// retry is kept only if it reads something; otherwise the original empty
/// decode stands. Silence (see [`has_speech`]) is never re-decoded.
///
/// `decode(pcm, offset_s)` is one window decode returning absolute-time
/// tokens. Returns the tokens and how many extra decodes the retry ran.
/// Only the total-collapse shape is handled; a partial
/// collapse (a normal prefix, then blank to the end) is not.
pub fn decode_with_zero_token_retry<F>(
    pcm: &[f32],
    offset_s: f32,
    decode: &mut F,
) -> anyhow::Result<(Vec<TokenSpan>, usize)>
where
    F: FnMut(&[f32], f32) -> anyhow::Result<Vec<TokenSpan>>,
{
    let tokens = decode(pcm, offset_s)?;
    if !tokens.is_empty() || pcm.len() <= ZERO_TOKEN_RETRY_MIN_SAMPLES || !has_speech(pcm) {
        return Ok((tokens, 0));
    }
    let mid = pcm.len() / 2;
    let (mut a, extra_a) = decode_with_zero_token_retry(&pcm[..mid], offset_s, decode)?;
    let mid_s = offset_s + mid as f32 / SAMPLE_RATE as f32;
    let (b, extra_b) = decode_with_zero_token_retry(&pcm[mid..], mid_s, decode)?;
    let extra = 2 + extra_a + extra_b;
    // The original read nothing, so any token from the halves is a gain; if
    // they read nothing either the result is the same empty decode (the
    // halves still cost their decodes, and the count says so).
    a.extend(b);
    Ok((a, extra))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tok(text: &str, start_s: f32, end_s: f32) -> TokenSpan {
        TokenSpan {
            text: text.to_string(),
            start_s,
            end_s,
            prob: 1.0,
        }
    }

    #[test]
    fn short_audio_is_one_window() {
        let w = plan_windows(80_000, WINDOW_SAMPLES, OVERLAP_SAMPLES);
        assert_eq!(
            w,
            vec![Window {
                start_sample: 0,
                len: 80_000
            }]
        );
    }

    #[test]
    fn exactly_one_window_is_not_split() {
        let w = plan_windows(WINDOW_SAMPLES, WINDOW_SAMPLES, OVERLAP_SAMPLES);
        assert_eq!(w.len(), 1);
        assert_eq!(w[0].len, WINDOW_SAMPLES);
    }

    #[test]
    fn long_audio_advances_by_window_minus_overlap() {
        // 40 s at 16 kHz.
        let w = plan_windows(640_000, WINDOW_SAMPLES, OVERLAP_SAMPLES);
        let starts: Vec<usize> = w.iter().map(|x| x.start_sample).collect();
        assert_eq!(starts, vec![0, 224_000, 448_000]);
        // The last window is short but still covers the tail.
        assert_eq!(w[2].len, 640_000 - 448_000);
        let last = w.last().unwrap();
        assert_eq!(last.start_sample + last.len, 640_000);
    }

    #[test]
    fn every_sample_is_covered() {
        for n in [1usize, 16_000, 239_999, 240_001, 500_000, 1_000_000] {
            let w = plan_windows(n, WINDOW_SAMPLES, OVERLAP_SAMPLES);
            assert_eq!(w[0].start_sample, 0);
            let last = w.last().unwrap();
            assert_eq!(last.start_sample + last.len, n, "n={n}");
            for pair in w.windows(2) {
                // Consecutive windows must actually overlap.
                assert!(pair[1].start_sample < pair[0].start_sample + pair[0].len);
            }
        }
    }

    #[test]
    fn seam_is_the_midpoint_of_the_overlap() {
        let w = Window {
            start_sample: 224_000,
            len: WINDOW_SAMPLES,
        };
        // window starts at 14.0 s, overlap is 1 s, so the seam is 14.5 s.
        assert!((seam_time_s(&w, OVERLAP_SAMPLES) - 14.5).abs() < 1e-4);
    }

    #[test]
    fn seam_drops_the_duplicate_copy_of_a_word() {
        // "over" is transcribed by both windows in the 14.0-15.0 s overlap.
        let mut kept = vec![tok(" roll", 13.6, 13.9), tok(" over", 14.6, 14.9)];
        let incoming = vec![tok(" over", 14.64, 14.96), tok(" now", 15.2, 15.5)];
        merge_at_seam(&mut kept, incoming, 14.5);
        let texts: Vec<&str> = kept.iter().map(|t| t.text.as_str()).collect();
        assert_eq!(texts, vec![" roll", " over", " now"]);
        // The surviving copy is the later window's, which saw the whole word.
        assert!((kept[1].start_s - 14.64).abs() < 1e-6);
    }

    #[test]
    fn seam_keeps_tokens_before_it_from_the_old_window() {
        let mut kept = vec![tok("a", 1.0, 1.2), tok("b", 14.0, 14.2)];
        merge_at_seam(&mut kept, vec![tok("c", 14.6, 14.8)], 14.5);
        let texts: Vec<&str> = kept.iter().map(|t| t.text.as_str()).collect();
        assert_eq!(texts, vec!["a", "b", "c"]);
    }

    #[test]
    fn seam_drops_a_stale_tail_from_the_old_window() {
        // The old window hallucinated past the seam; the new window is
        // better informed there.
        let mut kept = vec![tok("a", 13.0, 13.2), tok("junk", 14.8, 14.9)];
        merge_at_seam(&mut kept, vec![tok("real", 14.8, 14.9)], 14.5);
        let texts: Vec<&str> = kept.iter().map(|t| t.text.as_str()).collect();
        assert_eq!(texts, vec!["a", "real"]);
    }

    #[test]
    fn merging_an_empty_window_leaves_the_prefix_alone() {
        let mut kept = vec![tok("a", 1.0, 1.2)];
        merge_at_seam(&mut kept, vec![], 14.5);
        assert_eq!(kept.len(), 1);
    }

    /// A real case in miniature: the later window times
    /// the overlap words 160 ms LATE, so the clock seam keeps the earlier
    /// window's "you" and the later window's "you can" — "you can, you can".
    /// The aligned merge keeps each word once.
    #[test]
    fn disagreeing_clocks_duplicate_at_the_seam_and_the_aligned_merge_does_not() {
        let w = Window {
            start_sample: 224_000,
            len: WINDOW_SAMPLES,
        };
        // window B starts at 14.0 s; overlap 14.0–15.0 s; clock seam 14.5 s
        let a = vec![
            tok(" From", 13.7, 13.9),
            tok(" there", 13.9, 14.1),
            tok(",", 14.1, 14.15),
            tok(" you", 14.42, 14.5),
            tok(" can", 14.52, 14.62),
            tok(" fil", 14.7, 14.8),
        ];
        let b = vec![
            tok(" you", 14.58, 14.66),
            tok(" can", 14.68, 14.78),
            tok(" fil", 14.86, 14.96),
            tok("ter", 14.96, 15.05),
            tok(" the", 15.1, 15.2),
        ];
        let mut clock = a.clone();
        merge_at_seam(&mut clock, b.clone(), seam_time_s(&w, OVERLAP_SAMPLES));
        let texts: Vec<&str> = clock.iter().map(|t| t.text.as_str()).collect();
        assert_eq!(
            texts,
            vec![" From", " there", ",", " you", " you", " can", " fil", "ter", " the"],
            "the clock seam duplicates the word (this is the defect)"
        );
        let mut aligned = a;
        merge_aligned(&mut aligned, b, &w, OVERLAP_SAMPLES);
        let texts: Vec<&str> = aligned.iter().map(|t| t.text.as_str()).collect();
        assert_eq!(
            texts,
            vec![" From", " there", ",", " you", " can", " fil", "ter", " the"]
        );
    }

    /// The other direction: the later window times the words EARLY, so the
    /// clock seam drops "can" from both sides.
    #[test]
    fn early_clocks_destroy_a_word_at_the_seam_and_the_aligned_merge_does_not() {
        let w = Window {
            start_sample: 224_000,
            len: WINDOW_SAMPLES,
        };
        let a = vec![
            tok(" a", 13.0, 13.1),
            tok(" you", 14.42, 14.5),
            tok(" can", 14.52, 14.62),
        ];
        let b = vec![
            tok(" you", 14.28, 14.36),
            tok(" can", 14.38, 14.48),
            tok(" go", 14.6, 14.7),
        ];
        let mut clock = a.clone();
        merge_at_seam(&mut clock, b.clone(), seam_time_s(&w, OVERLAP_SAMPLES));
        let texts: Vec<&str> = clock.iter().map(|t| t.text.as_str()).collect();
        assert_eq!(
            texts,
            vec![" a", " you", " go"],
            "the clock seam loses 'can'"
        );
        let mut aligned = a;
        merge_aligned(&mut aligned, b, &w, OVERLAP_SAMPLES);
        let texts: Vec<&str> = aligned.iter().map(|t| t.text.as_str()).collect();
        assert_eq!(texts, vec![" a", " you", " can", " go"]);
    }

    /// No agreeing run — the windows heard different things in the overlap
    /// — falls back to the clock seam exactly.
    #[test]
    fn aligned_merge_falls_back_to_the_clock_seam_when_the_windows_disagree() {
        let w = Window {
            start_sample: 224_000,
            len: WINDOW_SAMPLES,
        };
        let a = vec![tok(" roll", 13.6, 13.9), tok(" over", 14.6, 14.9)];
        let b = vec![tok(" hover", 14.64, 14.96), tok(" now", 15.2, 15.5)];
        let mut clock = a.clone();
        merge_at_seam(&mut clock, b.clone(), seam_time_s(&w, OVERLAP_SAMPLES));
        let mut aligned = a;
        merge_aligned(&mut aligned, b, &w, OVERLAP_SAMPLES);
        assert_eq!(aligned, clock);
    }

    /// A common token whose clocks are far apart is not an anchor: "the"
    /// at 14.05 s in one window and 14.95 s in the other are two words.
    #[test]
    fn a_common_token_far_apart_in_time_is_not_an_anchor() {
        let w = Window {
            start_sample: 224_000,
            len: WINDOW_SAMPLES,
        };
        let a = vec![tok(" the", 14.05, 14.1), tok(" cat", 14.2, 14.4)];
        let b = vec![
            tok(" dog", 14.6, 14.8),
            tok(" the", 14.95, 15.0),
            tok(" end", 15.1, 15.3),
        ];
        let mut clock = a.clone();
        merge_at_seam(&mut clock, b.clone(), seam_time_s(&w, OVERLAP_SAMPLES));
        let mut aligned = a;
        merge_aligned(&mut aligned, b, &w, OVERLAP_SAMPLES);
        assert_eq!(aligned, clock);
        let texts: Vec<&str> = aligned.iter().map(|t| t.text.as_str()).collect();
        assert_eq!(texts, vec![" the", " cat", " dog", " the", " end"]);
    }

    /// Ties between equal-length runs go to the closer clocks, and a run
    /// is preferred over any single-token match.
    #[test]
    fn the_longest_run_wins_over_a_stray_single_match() {
        let a = vec![
            tok(" a", 14.0, 14.1),
            tok(" b", 14.2, 14.3),
            tok(" c", 14.4, 14.5),
            tok(" a", 14.6, 14.7),
        ];
        let b = vec![
            tok(" b", 14.25, 14.35),
            tok(" c", 14.45, 14.55),
            tok(" z", 14.7, 14.8),
        ];
        assert_eq!(longest_agreeing_run(&a, &b), Some((1, 0, 2)));
        assert_eq!(longest_agreeing_run(&a, &[]), None);
    }

    #[test]
    fn first_window_at_seam_zero_keeps_everything() {
        let mut kept: Vec<TokenSpan> = Vec::new();
        merge_at_seam(&mut kept, vec![tok("a", 0.0, 0.1), tok("b", 0.2, 0.3)], 0.0);
        assert_eq!(kept.len(), 2);
    }

    // --- silence-aligned window starts ---

    /// `secs` of 16 kHz audio: a 300 Hz tone everywhere except the given
    /// `[from, to)` second ranges, which are digital silence.
    fn tone_with_silences(secs: f32, silences: &[(f32, f32)]) -> Vec<f32> {
        let n = (secs * SAMPLE_RATE as f32) as usize;
        (0..n)
            .map(|i| {
                let t = i as f32 / SAMPLE_RATE as f32;
                if silences.iter().any(|&(a, b)| t >= a && t < b) {
                    0.0
                } else {
                    (t * 300.0 * std::f32::consts::TAU).sin() * 0.5
                }
            })
            .collect()
    }

    fn starts(w: &[Window]) -> Vec<usize> {
        w.iter().map(|x| x.start_sample).collect()
    }

    /// A fake decoder that collapses (returns nothing) on any slice longer
    /// than `collapse_over` samples and otherwise reads one token spanning
    /// the slice. Records every `(len, offset_s)` it was asked for.
    fn collapsing_decoder(
        collapse_over: usize,
        calls: &mut Vec<(usize, f32)>,
    ) -> impl FnMut(&[f32], f32) -> anyhow::Result<Vec<TokenSpan>> + '_ {
        move |pcm, off| {
            calls.push((pcm.len(), off));
            if pcm.len() > collapse_over {
                return Ok(vec![]);
            }
            let end = off + pcm.len() as f32 / SAMPLE_RATE as f32;
            Ok(vec![tok(&format!(" w{}", calls.len()), off, end)])
        }
    }

    #[test]
    fn a_collapsed_speech_window_is_re_decoded_as_two_halves() {
        let pcm = tone_with_silences(10.0, &[]);
        let mut calls = Vec::new();
        let (tokens, extra) = {
            let mut dec = collapsing_decoder(pcm.len() - 1, &mut calls);
            decode_with_zero_token_retry(&pcm, 2.0, &mut dec).unwrap()
        };
        assert_eq!(extra, 2);
        assert_eq!(calls, vec![(160_000, 2.0), (80_000, 2.0), (80_000, 7.0)]);
        // The halves concatenate in order, on the absolute clock.
        let got: Vec<(String, f32, f32)> = tokens
            .iter()
            .map(|t| (t.text.clone(), t.start_s, t.end_s))
            .collect();
        assert_eq!(
            got,
            vec![(" w2".into(), 2.0, 7.0), (" w3".into(), 7.0, 12.0)]
        );
    }

    #[test]
    fn a_silent_window_that_decodes_to_nothing_is_not_re_decoded() {
        let pcm = vec![0f32; 10 * SAMPLE_RATE];
        let mut calls = Vec::new();
        let (tokens, extra) = {
            let mut dec = collapsing_decoder(0, &mut calls);
            decode_with_zero_token_retry(&pcm, 0.0, &mut dec).unwrap()
        };
        assert!(tokens.is_empty());
        assert_eq!(extra, 0);
        assert_eq!(calls.len(), 1);
    }

    #[test]
    fn a_window_that_decodes_is_left_alone() {
        let pcm = tone_with_silences(10.0, &[]);
        let mut calls = Vec::new();
        let (tokens, extra) = {
            let mut dec = collapsing_decoder(usize::MAX, &mut calls);
            decode_with_zero_token_retry(&pcm, 0.0, &mut dec).unwrap()
        };
        assert_eq!(tokens.len(), 1);
        assert_eq!(extra, 0);
        assert_eq!(calls.len(), 1);
    }

    #[test]
    fn halves_that_collapse_recurse_until_the_minimum_length() {
        // 15 s that collapses at every length: 15 -> 7.5 + 7.5 -> four
        // 3.75 s quarters, which are under 4 s and are not split again.
        let pcm = tone_with_silences(15.0, &[]);
        let mut calls = Vec::new();
        let (tokens, extra) = {
            let mut dec = collapsing_decoder(0, &mut calls);
            decode_with_zero_token_retry(&pcm, 0.0, &mut dec).unwrap()
        };
        assert!(
            tokens.is_empty(),
            "an unrecovered retry keeps the empty decode"
        );
        assert_eq!(extra, 6);
        assert_eq!(calls.len(), 7);
        assert!(calls.iter().all(|&(len, _)| len >= 60_000));
    }

    #[test]
    fn a_short_collapsed_window_is_not_split() {
        let pcm = tone_with_silences(3.0, &[]);
        let mut calls = Vec::new();
        let (_, extra) = {
            let mut dec = collapsing_decoder(0, &mut calls);
            decode_with_zero_token_retry(&pcm, 0.0, &mut dec).unwrap()
        };
        assert_eq!(extra, 0);
        assert_eq!(calls.len(), 1);
    }

    #[test]
    fn a_silent_half_is_not_re_decoded_again() {
        // Speech only in the first 5 s of a 12 s window: the silent second
        // half collapses but is not split further.
        let pcm = tone_with_silences(12.0, &[(5.0, 12.0)]);
        let mut calls = Vec::new();
        let (tokens, extra) = {
            let mut dec = collapsing_decoder(50_000, &mut calls);
            decode_with_zero_token_retry(&pcm, 0.0, &mut dec).unwrap()
        };
        // 12 s -> 6 s + 6 s; the first 6 s collapses and splits into 3 s
        // halves that read; the silent second 6 s is decoded once only.
        assert_eq!(
            calls.iter().map(|c| c.0).collect::<Vec<_>>(),
            vec![192_000, 96_000, 48_000, 48_000, 96_000]
        );
        assert_eq!(extra, 4);
        assert_eq!(tokens.len(), 2);
    }

    #[test]
    fn silence_aligned_short_audio_is_still_one_window() {
        let pcm = tone_with_silences(5.0, &[]);
        let w = plan_windows_silence_aligned(&pcm, WINDOW_SAMPLES, OVERLAP_SAMPLES);
        assert_eq!(starts(&w), vec![0]);
        assert_eq!(w[0].len, pcm.len());
    }

    #[test]
    fn silence_aligned_moves_the_start_into_the_nearby_gap() {
        // Nominal hop puts window 1 at 14.0 s, mid-tone. There is a 200 ms
        // silence at 13.0 s, inside the ±2 s search band.
        let pcm = tone_with_silences(40.0, &[(13.0, 13.2), (27.0, 27.2)]);
        let w = plan_windows_silence_aligned(&pcm, WINDOW_SAMPLES, OVERLAP_SAMPLES);
        let s1 = w[1].start_s();
        assert!(
            (13.0..13.2).contains(&s1),
            "window 1 should start in the silence, got {s1} s"
        );
        // Window 2's nominal hop is one hop past the MOVED start, so the
        // 27.0 s silence is again inside its band.
        let s2 = w[2].start_s();
        assert!(
            (27.0..27.2).contains(&s2),
            "window 2 should start in the silence, got {s2} s"
        );
    }

    #[test]
    fn silence_aligned_falls_back_to_the_nominal_hop_without_a_dip() {
        let pcm = tone_with_silences(40.0, &[]);
        let fixed = plan_windows(pcm.len(), WINDOW_SAMPLES, OVERLAP_SAMPLES);
        let w = plan_windows_silence_aligned(&pcm, WINDOW_SAMPLES, OVERLAP_SAMPLES);
        assert_eq!(w, fixed, "a flat band must keep the fixed hop");
    }

    #[test]
    fn silence_aligned_will_not_take_a_dip_that_costs_the_minimum_overlap() {
        // The only silence is at 14.9 s: later than the nominal 14.0 s hop by
        // more than the 0.5 s of slack the overlap leaves, so it is out of
        // bounds and the nominal hop stands.
        let pcm = tone_with_silences(40.0, &[(14.9, 15.1)]);
        let w = plan_windows_silence_aligned(&pcm, WINDOW_SAMPLES, OVERLAP_SAMPLES);
        assert_eq!(w[1].start_sample, 224_000);
    }

    #[test]
    fn silence_aligned_windows_stay_inside_the_encoder_and_keep_the_overlap() {
        for (secs, silences) in [
            (40.0f32, vec![(13.0f32, 13.3f32), (27.4, 27.9)]),
            (62.0, vec![(12.5, 12.7), (26.2, 26.4), (40.9, 41.3)]),
            (31.0, vec![(15.6, 16.0)]),
        ] {
            let pcm = tone_with_silences(secs, &silences);
            let w = plan_windows_silence_aligned(&pcm, WINDOW_SAMPLES, OVERLAP_SAMPLES);
            assert_eq!(w[0].start_sample, 0);
            let last = w.last().unwrap();
            assert_eq!(last.end_sample(), pcm.len(), "{secs}s must be covered");
            for pair in w.windows(2) {
                assert!(pair[1].start_sample > pair[0].start_sample, "must advance");
                assert!(pair[0].len <= WINDOW_SAMPLES, "window exceeds the encoder");
                assert!(
                    actual_overlap(&pair[0], &pair[1]) >= MIN_OVERLAP_SAMPLES,
                    "overlap fell below 0.5 s at {secs}s"
                );
            }
            assert!(last.len <= WINDOW_SAMPLES);
        }
    }

    #[test]
    fn actual_overlap_is_the_nominal_one_under_a_fixed_hop() {
        let w = plan_windows(640_000, WINDOW_SAMPLES, OVERLAP_SAMPLES);
        for pair in w.windows(2) {
            assert_eq!(actual_overlap(&pair[0], &pair[1]), OVERLAP_SAMPLES);
        }
    }

    // --- gap repair ---

    fn two_windows() -> Vec<Window> {
        plan_windows(400_000, WINDOW_SAMPLES, OVERLAP_SAMPLES)
    }

    /// A gap struct as `find_gaps` would build it, seam label resolved
    /// against the two-window plan.
    fn gap_at(at: usize, start_s: f32, end_s: f32) -> TranscriptGap {
        let seam_s = seam_regions(&two_windows())
            .iter()
            .find(|&&(rs, re)| start_s < re && end_s > rs)
            .map(|&(rs, re)| (rs + re) / 2.0);
        TranscriptGap {
            at,
            start_s,
            end_s,
            at_seam: seam_s.is_some(),
            seam_s,
        }
    }

    #[test]
    fn a_long_gap_over_the_seam_is_found() {
        // Seam region is 14.0-15.0 s; the transcript jumps 13.6 -> 15.8 s.
        let tokens = vec![tok(" a", 13.4, 13.6), tok(" b", 15.8, 16.0)];
        let gaps = find_gaps(&tokens, &two_windows(), SEAM_GAP_MIN_S);
        assert_eq!(gaps.len(), 1);
        assert_eq!(gaps[0].at, 1);
        assert!((gaps[0].len_s() - 2.2).abs() < 1e-5);
        assert!(gaps[0].at_seam);
        assert!((gaps[0].seam_s.unwrap() - 14.5).abs() < 1e-4);
    }

    /// The only real hole a 62 s recording contained: 10.0-19.3 s of transcript silence
    /// wholly inside window 0, which emitted blank over audible speech.
    #[test]
    fn a_long_gap_away_from_any_seam_is_found_and_labelled_not_at_seam() {
        // 4-8 s: wholly inside window 0 (0-15 s), nowhere near the 14-15 s
        // seam region.
        let tokens = vec![tok(" a", 3.8, 4.0), tok(" b", 8.0, 8.2)];
        let gaps = find_gaps(&tokens, &two_windows(), SEAM_GAP_MIN_S);
        assert_eq!(gaps.len(), 1, "every gap over the threshold is a candidate");
        assert_eq!(gaps[0].at, 1);
        assert!((gaps[0].len_s() - 4.0).abs() < 1e-5);
        assert!(
            !gaps[0].at_seam,
            "the seam relation is a label, not a filter"
        );
        assert_eq!(gaps[0].seam_s, None);
    }

    #[test]
    fn a_short_gap_at_the_seam_is_left_alone() {
        let tokens = vec![tok(" a", 14.0, 14.2), tok(" b", 15.1, 15.3)];
        assert!(find_gaps(&tokens, &two_windows(), SEAM_GAP_MIN_S).is_empty());
    }

    #[test]
    fn the_repair_window_is_centred_on_the_gap_and_bounded_by_the_audio() {
        let gap = gap_at(1, 13.6, 15.8);
        // Plenty of audio either side: centred on 14.7 s, so 7.2-22.2 s.
        let w = repair_window(&gap, 16_000 * 60, WINDOW_SAMPLES);
        assert_eq!(w.len, WINDOW_SAMPLES);
        assert!((w.start_s() - 7.2).abs() < 1e-3, "got {}", w.start_s());
        assert!(w.start_s() < gap.start_s && w.end_s() > gap.end_s);
        // A 25 s clip has room around 14.7 s, so the window is still centred.
        let w = repair_window(&gap, 400_000, WINDOW_SAMPLES);
        assert_eq!((w.start_sample, w.len), (115_200, WINDOW_SAMPLES));
        // A gap near the END of that clip slides the window back, never past it.
        let late = gap_at(1, 22.0, 24.0);
        let w = repair_window(&late, 400_000, WINDOW_SAMPLES);
        assert_eq!(w.end_sample(), 400_000);
        assert_eq!(w.len, WINDOW_SAMPLES);
        assert!(w.start_s() < late.start_s && w.end_s() >= late.end_s);
        // Audio shorter than one window: the whole clip.
        let w = repair_window(&gap, 200_000, WINDOW_SAMPLES);
        assert_eq!((w.start_sample, w.len), (0, 200_000));
    }

    #[test]
    fn only_tokens_wholly_inside_the_gap_are_repaired_in() {
        let gap = gap_at(1, 13.6, 15.8);
        let fresh = vec![
            tok(" a", 13.4, 13.62), // the fresh window's copy of the word before
            tok(" quick", 14.1, 14.4),
            tok(" brown", 14.5, 14.9),
            tok(" b", 15.75, 16.05), // its copy of the word after
        ];
        let inside = tokens_in_gap(&fresh, &gap, " a", " b");
        let texts: Vec<&str> = inside.iter().map(|t| t.text.as_str()).collect();
        assert_eq!(texts, vec![" quick", " brown"]);
    }

    #[test]
    fn a_repeated_edge_word_inside_the_gap_is_dropped() {
        let gap = gap_at(1, 13.6, 15.8);
        // Both copies land inside the gap; they are the neighbours again.
        let fresh = vec![
            tok(" a", 13.65, 13.8),
            tok(" quick", 14.1, 14.4),
            tok(" b", 15.5, 15.7),
        ];
        let inside = tokens_in_gap(&fresh, &gap, " a", " b");
        let texts: Vec<&str> = inside.iter().map(|t| t.text.as_str()).collect();
        assert_eq!(texts, vec![" quick"]);
    }

    #[test]
    fn a_blank_repair_window_confirms_silence() {
        let gap = gap_at(1, 13.6, 15.8);
        assert!(tokens_in_gap(&[], &gap, " a", " b").is_empty());
        let mut tokens = vec![tok(" a", 13.4, 13.6), tok(" b", 15.8, 16.0)];
        assert_eq!(splice_gap(&mut tokens, &gap, &[]), 0);
        assert_eq!(tokens.len(), 2);
    }

    #[test]
    fn splicing_keeps_the_transcript_monotonic() {
        let gap = gap_at(1, 13.6, 15.8);
        let mut tokens = vec![tok(" a", 13.4, 13.6), tok(" b", 15.8, 16.0)];
        // Deliberately out of bounds on both sides and out of order in time.
        let fresh = vec![tok(" x", 13.0, 14.0), tok(" y", 13.9, 16.4)];
        assert_eq!(splice_gap(&mut tokens, &gap, &fresh), 2);
        let texts: Vec<&str> = tokens.iter().map(|t| t.text.as_str()).collect();
        assert_eq!(texts, vec![" a", " x", " y", " b"]);
        for pair in tokens.windows(2) {
            assert!(
                pair[0].start_s <= pair[1].start_s,
                "starts must not go back"
            );
        }
        for t in &tokens {
            assert!(t.end_s >= t.start_s);
        }
        assert!(tokens[1].start_s >= gap.start_s && tokens[2].end_s <= gap.end_s);
    }

    #[test]
    fn several_gaps_splice_back_to_front_without_shifting_indices() {
        let windows = plan_windows(16_000 * 45, WINDOW_SAMPLES, OVERLAP_SAMPLES);
        let mut tokens = vec![
            tok(" one", 13.0, 13.2),
            tok(" two", 15.4, 15.6),
            tok(" three", 27.6, 27.8),
            tok(" four", 30.0, 30.2),
        ];
        let gaps = find_gaps(&tokens, &windows, SEAM_GAP_MIN_S);
        // Two at seams (13.2-15.4 over 14-15 s, 27.8-30.0 over 28-29 s) and
        // the 12 s one between them.
        assert_eq!(gaps.len(), 3);
        assert_eq!(
            gaps.iter().map(|g| g.at_seam).collect::<Vec<_>>(),
            vec![true, false, true]
        );
        for gap in gaps.iter().rev() {
            splice_gap(&mut tokens, gap, &[tok(" X", gap.start_s, gap.end_s)]);
        }
        let texts: Vec<&str> = tokens.iter().map(|t| t.text.as_str()).collect();
        assert_eq!(
            texts,
            vec![" one", " X", " two", " X", " three", " X", " four"]
        );
    }

    /// The fresh window has its own clock, and on
    /// a 62 s recording it timed the recovered phrase's first word a few
    /// ms before the gap start. The strict "wholly inside" filter dropped
    /// it and the transcript read ` nine radio check.`
    #[test]
    fn a_word_starting_just_before_the_gap_is_admitted() {
        let gap = gap_at(1, 13.6, 15.8);
        let fresh = vec![
            // 100 ms before the gap start, and it opens a word.
            tok(" Fox", 13.5, 13.9),
            tok(" nine", 13.9, 14.3),
            tok(" radio", 14.4, 14.8),
            tok(" check", 14.9, 15.3),
        ];
        let inside = tokens_in_gap(&fresh, &gap, " a", " b");
        let texts: Vec<&str> = inside.iter().map(|t| t.text.as_str()).collect();
        assert_eq!(texts, vec![" Fox", " nine", " radio", " check"]);
        // Clamped back into the gap on the way in, so the transcript stays
        // monotonic.
        let mut tokens = vec![tok(" a", 13.4, 13.6), tok(" b", 15.8, 16.0)];
        assert_eq!(splice_gap(&mut tokens, &gap, &inside), 4);
        assert!(tokens[1].start_s >= gap.start_s);
    }

    #[test]
    fn a_word_fragment_before_the_gap_is_not_admitted() {
        let gap = gap_at(1, 13.6, 15.8);
        // "ox" continues the word already in the transcript; admitting it
        // would splice half a word back in.
        let fresh = vec![tok("ox", 13.5, 13.9), tok(" nine", 13.9, 14.3)];
        let inside = tokens_in_gap(&fresh, &gap, " a", " b");
        let texts: Vec<&str> = inside.iter().map(|t| t.text.as_str()).collect();
        assert_eq!(texts, vec![" nine"]);
    }

    /// A splice always starts a word. An earlier version spliced the fresh window's
    /// full stop for `the last part.` and produced `the last part..`
    /// once the edge test compared words rather than pieces.
    #[test]
    fn a_splice_never_starts_mid_word() {
        let gap = gap_at(1, 13.6, 15.8);
        // Both are inside the gap on the clock, both continue the word the
        // transcript already ended on.
        let fresh = vec![
            tok(".", 13.65, 13.7),
            tok("ox", 13.7, 13.8),
            tok(" nine", 13.9, 14.3),
        ];
        let inside = tokens_in_gap(&fresh, &gap, " thing", " b");
        let texts: Vec<&str> = inside.iter().map(|t| t.text.as_str()).collect();
        assert_eq!(texts, vec![" nine"]);
        assert!(detokenised(&inside).starts_with(char::is_alphanumeric));
    }

    fn detokenised(tokens: &[TokenSpan]) -> String {
        crate::detokenise(tokens.iter().map(|t| t.text.as_str()))
    }

    #[test]
    fn a_word_too_far_before_the_gap_is_not_admitted() {
        let gap = gap_at(1, 13.6, 15.8);
        // 400 ms early: past the tolerance, so it is the fresh window's own
        // decode of audio the transcript already covers.
        let fresh = vec![tok(" early", 13.2, 13.5), tok(" nine", 13.9, 14.3)];
        let inside = tokens_in_gap(&fresh, &gap, " a", " b");
        let texts: Vec<&str> = inside.iter().map(|t| t.text.as_str()).collect();
        assert_eq!(texts, vec![" nine"]);
    }

    /// The piece
    /// before the gap was `?`, so the fresh window's re-decode of `it` did
    /// not look like an edge copy and ` it` spliced into
    /// `what time is it? it Next word`. The edge test compares WORDS.
    #[test]
    fn a_re_decode_of_the_neighbouring_word_is_dropped_even_when_the_piece_is_punctuation() {
        let gap = gap_at(1, 13.6, 15.8);
        let fresh = vec![
            tok(" it", 13.7, 13.9),
            tok(" quick", 14.1, 14.4),
            tok(" Radio", 15.4, 15.7),
        ];
        // The transcript reads "... is it?" before the gap and "Radio ..."
        // after it; both neighbours come in as whole words.
        let inside = tokens_in_gap(&fresh, &gap, " it?", " Radio");
        let texts: Vec<&str> = inside.iter().map(|t| t.text.as_str()).collect();
        assert_eq!(texts, vec![" quick"]);
        // Multi-piece words on both sides are grouped before comparison.
        let fresh = vec![
            tok(" ra", 13.7, 13.8),
            tok("dio", 13.8, 13.9),
            tok(" quick", 14.1, 14.4),
        ];
        let inside = tokens_in_gap(&fresh, &gap, "Radio.", " b");
        let texts: Vec<&str> = inside.iter().map(|t| t.text.as_str()).collect();
        assert_eq!(texts, vec![" quick"], "case and punctuation are folded");
    }

    /// A punctuation-only fresh decode spliced
    /// `standing by..` into the transcript.
    #[test]
    fn a_punctuation_only_repair_is_refused() {
        let gap = gap_at(1, 13.6, 15.8);
        // Space-prefixed, so they open "words" and survive the boundary and
        // edge tests: they are "inside" the gap and repeat no neighbour.
        let fresh = vec![tok(" -", 14.0, 14.1), tok(" ...", 15.0, 15.1)];
        let inside = tokens_in_gap(&fresh, &gap, " a", " b");
        assert_eq!(inside.len(), 2);
        assert!(!has_content(&inside));
        let mut tokens = vec![tok(" a", 13.4, 13.6), tok(" b", 15.8, 16.0)];
        assert_eq!(splice_gap(&mut tokens, &gap, &inside), 0);
        let texts: Vec<&str> = tokens.iter().map(|t| t.text.as_str()).collect();
        assert_eq!(texts, vec![" a", " b"], "no `..` in the transcript");
        // One real word anywhere in the run is enough to make it a phrase.
        assert!(has_content(&[tok(".", 14.0, 14.1), tok(" by", 14.2, 14.4)]));
    }
}
