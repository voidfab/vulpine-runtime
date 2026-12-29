// Copyright (c) The Vulpine authors. Licensed under MIT OR Apache-2.0 (see the
// workspace `license` field).
//
//! Stable-word commit for partial hypotheses adapted from asr-api's
//! `src/chunking.rs::WordCommitter` (MIT, Copyright (c) 2026 Wavey AI;
//! https://github.com/wavey-ai/asr-api, THIRD_PARTY_NOTICES.md).
//!
//! A hypothesis over a still-open speech segment is unstable at its end:
//! the last word or two change when the next 200 ms of audio arrive. asr-api
//! solved this for window+overlap streaming with one rule — **a word is
//! committed only when it ENDS inside the stable part of the window**, never
//! inside the unstable tail — plus two guards: a word whose end lies within
//! 25 ms of the last committed end is a re-recognition of the same word
//! (dedupe), and emitted times are clamped monotonic. The committed stream is
//! append-only: a partial never retracts, which is what speculation and the
//! frontend's interim text need. The final recognition of the closed segment
//! supersedes the committed prefix.

use crate::TokenSpan;

/// Re-recognised word whose end lands within this of the last committed end
/// is the same word, not a new one.
pub const DEDUPE_EPSILON_MS: u64 = 25;

/// A word with its span inside the recognised audio (ms from the slice
/// start).
#[derive(Debug, Clone, PartialEq)]
pub struct TimedWord {
    pub text: String,
    pub start_ms: u64,
    pub end_ms: u64,
    /// The mean of the joint's probability over the word's
    /// pieces (`Emit.prob`); 1.0 where the recogniser gives none.
    pub prob: f32,
}

/// A word the committer has emitted; `index` is its position in the
/// append-only stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommittedWord {
    pub index: u64,
    pub text: String,
    pub start_ms: u64,
    pub end_ms: u64,
}

/// Group sub-word pieces into words. A piece whose text starts with a space
/// begins a new word (the vocabulary's word-boundary marker is resolved to a
/// space by `detokenise_piece`); the word's span runs from its first piece's
/// start to its last piece's end.
///
/// A piece that is ONLY the marker (SentencePiece's standalone `▁`, which
/// the vocabulary uses before digits and some symbols) is a boundary too:
/// the next piece starts a word. Without that "at 5" grouped as "at5" and a
/// text rebuilt from the words disagreed with the decoder's own text.
///
/// A word's `prob` is the mean of its pieces'.
pub fn words_from_tokens(tokens: &[TokenSpan]) -> Vec<TimedWord> {
    let mut words: Vec<TimedWord> = Vec::new();
    // Pieces folded into the last word so far, for its mean probability.
    let mut pieces = 0u32;
    let mut boundary = true;
    for token in tokens {
        let starts_word = boundary || token.text.starts_with(char::is_whitespace);
        let piece = token.text.trim();
        let start_ms = seconds_to_ms(token.start_s);
        let end_ms = seconds_to_ms(token.end_s).max(start_ms);
        if piece.is_empty() {
            boundary |= !token.text.is_empty();
            continue;
        }
        boundary = token.text.ends_with(char::is_whitespace);
        let prob = if token.prob.is_finite() {
            token.prob.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if starts_word {
            words.push(TimedWord {
                text: piece.to_string(),
                start_ms,
                end_ms,
                prob,
            });
            pieces = 1;
        } else if let Some(last) = words.last_mut() {
            last.text.push_str(piece);
            last.end_ms = last.end_ms.max(end_ms);
            let next_pieces = pieces.saturating_add(1);
            last.prob = ((f64::from(last.prob) * f64::from(pieces) + f64::from(prob))
                / f64::from(next_pieces)) as f32;
            pieces = next_pieces;
        }
    }
    words.retain(|word| !word.text.is_empty());
    words
}

fn seconds_to_ms(seconds: f32) -> u64 {
    if !seconds.is_finite() || seconds <= 0.0 {
        return 0;
    }
    let ms = (f64::from(seconds) * 1000.0).round();
    if !ms.is_finite() || ms >= (u64::MAX / 2) as f64 {
        return 0;
    }
    ms as u64
}

/// The append-only committer for one open segment.
#[derive(Debug, Default)]
pub struct WordCommitter {
    next_index: u64,
    last_committed_end_ms: Option<u64>,
    last_output_end_ms: Option<u64>,
    committed: Vec<CommittedWord>,
    /// A word inside the
    /// stable region whose `prob` is under this stays in the mutable tail
    /// one more window. 0.0 (the default) judges by position alone.
    min_word_prob: f32,
    /// The word held back on the last pass: its stream position and text.
    /// The same word at the same position on the next pass has waited its
    /// window and commits; a different word there is judged afresh.
    held: Option<(usize, String)>,
}

impl WordCommitter {
    /// A committer with the confidence holdback (`min_word_prob`,
    /// 0.0..=1.0; 0.0 is the default committer).
    pub fn with_min_word_prob(min_word_prob: f32) -> Self {
        let min_word_prob = if min_word_prob.is_finite() {
            min_word_prob.clamp(0.0, 1.0)
        } else {
            0.0
        };
        Self {
            min_word_prob,
            ..Self::default()
        }
    }

    /// Feeds one hypothesis over the segment so far. `stable_limit_ms` is
    /// where the stable part of the audio ends (slice length minus the
    /// unstable tail); with `is_final` every word is stable. Returns the
    /// words newly committed by this call.
    pub fn commit(
        &mut self,
        stable_limit_ms: u64,
        is_final: bool,
        words: &[TimedWord],
    ) -> Vec<CommittedWord> {
        let mut emitted = Vec::new();
        // Index anchor: every pass re-recognises the whole open segment, so
        // its first `committed.len()` words ARE the committed prefix (same
        // words, timestamps drifted by up to an encoder frame). asr-api's
        // 25 ms end-time dedupe alone assumed fixed windows; on a growing
        // window it re-committed every word (10
        // committed for 5 final words in one test), so the anchor
        // is by position and the time check is only a guard.
        let already = self.committed.len();
        for word in words.iter().skip(already) {
            if word.text.trim().is_empty() {
                continue;
            }
            if !is_final && word.end_ms > stable_limit_ms {
                // Ends inside the unstable tail; so does everything after it.
                break;
            }
            if let Some(last_end) = self.last_committed_end_ms {
                if word.end_ms <= last_end.saturating_add(DEDUPE_EPSILON_MS) {
                    // A re-emission of the last word, not a new one.
                    continue;
                }
            }
            if !is_final
                && self.min_word_prob > 0.0
                && (!word.prob.is_finite() || word.prob < self.min_word_prob)
            {
                // Unsure: hold it one window (the words behind it wait too),
                // unless this very word already waited on the last pass.
                let at = self.committed.len();
                let waited = self
                    .held
                    .as_ref()
                    .is_some_and(|(held_at, text)| *held_at == at && *text == word.text);
                if !waited {
                    self.held = Some((at, word.text.clone()));
                    break;
                }
            }
            self.held = None;
            let mut start_ms = word.start_ms;
            let mut end_ms = word.end_ms;
            if let Some(last_output_end) = self.last_output_end_ms {
                start_ms = start_ms.max(last_output_end);
                end_ms = end_ms.max(start_ms.saturating_add(1));
            }
            let committed = CommittedWord {
                index: self.next_index,
                text: word.text.clone(),
                start_ms,
                end_ms,
            };
            self.next_index = self.next_index.saturating_add(1);
            self.last_committed_end_ms = Some(word.end_ms);
            self.last_output_end_ms = Some(end_ms);
            self.committed.push(committed.clone());
            emitted.push(committed);
        }
        emitted
    }

    /// Everything committed so far, space-joined.
    pub fn committed_text(&self) -> String {
        self.committed
            .iter()
            .map(|word| word.text.as_str())
            .collect::<Vec<_>>()
            .join(" ")
    }

    pub fn committed(&self) -> &[CommittedWord] {
        &self.committed
    }

    pub fn len(&self) -> usize {
        self.committed.len()
    }

    pub fn is_empty(&self) -> bool {
        self.committed.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(text: &str, start_ms: u64, end_ms: u64) -> TimedWord {
        scored(text, start_ms, end_ms, 1.0)
    }

    fn scored(text: &str, start_ms: u64, end_ms: u64, prob: f32) -> TimedWord {
        TimedWord {
            text: text.to_string(),
            start_ms,
            end_ms,
            prob,
        }
    }

    fn texts(words: &[CommittedWord]) -> Vec<&str> {
        words.iter().map(|w| w.text.as_str()).collect()
    }

    /// One pass where every word is inside the stable region;
    /// "nine" is the joint's unsure word.
    fn unsure_nine() -> Vec<TimedWord> {
        vec![
            scored("fox", 0, 400, 0.95),
            scored("nine", 450, 800, 0.40),
            scored("what", 850, 1_200, 0.90),
        ]
    }

    #[test]
    fn a_low_probability_word_in_the_stable_region_waits_one_more_window() {
        let mut committer = WordCommitter::with_min_word_prob(0.7);
        let first = committer.commit(2_000, false, &unsure_nine());
        // "nine" is held in the mutable tail; "what" may not jump it.
        assert_eq!(texts(&first), ["fox"]);
        // The next window re-reads it, still unsure: it has waited its one
        // window, so it commits, and the word behind it follows.
        let second = committer.commit(2_500, false, &unsure_nine());
        assert_eq!(texts(&second), ["nine", "what"]);
        assert_eq!(committer.committed_text(), "fox nine what");
        assert_eq!(second[0].index, 1);
    }

    #[test]
    fn a_high_probability_word_in_the_stable_region_commits_at_once() {
        let mut committer = WordCommitter::with_min_word_prob(0.7);
        let words = vec![scored("fox", 0, 400, 0.95), scored("nine", 450, 800, 0.85)];
        assert_eq!(
            texts(&committer.commit(2_000, false, &words)),
            ["fox", "nine"]
        );
    }

    #[test]
    fn tau_zero_commits_the_unsure_word_with_the_sure_one_as_today() {
        for mut committer in [
            WordCommitter::default(),
            WordCommitter::with_min_word_prob(0.0),
        ] {
            let first = committer.commit(2_000, false, &unsure_nine());
            assert_eq!(texts(&first), ["fox", "nine", "what"]);
        }
    }

    #[test]
    fn a_held_word_the_next_window_rewrites_is_judged_afresh() {
        let mut committer = WordCommitter::with_min_word_prob(0.7);
        committer.commit(2_000, false, &unsure_nine());
        // The next window hears "night", still unsure: a different word at
        // the held position waits its own window.
        let rewritten = vec![
            scored("fox", 0, 400, 0.95),
            scored("night", 450, 800, 0.50),
            scored("what", 850, 1_200, 0.90),
        ];
        assert!(committer.commit(2_500, false, &rewritten).is_empty());
        // A sure reading commits at once.
        let sure = vec![
            scored("fox", 0, 400, 0.95),
            scored("nine", 450, 800, 0.92),
            scored("what", 850, 1_200, 0.90),
        ];
        assert_eq!(
            texts(&committer.commit(3_000, false, &sure)),
            ["nine", "what"]
        );
    }

    #[test]
    fn the_final_pass_commits_unsure_words_without_waiting() {
        let mut committer = WordCommitter::with_min_word_prob(0.85);
        let last = committer.commit(1_000, true, &unsure_nine());
        assert_eq!(texts(&last), ["fox", "nine", "what"]);
    }

    #[test]
    fn piece_probabilities_average_into_the_word() {
        let span = |text: &str, start_s: f32, end_s: f32, prob: f32| TokenSpan {
            text: text.into(),
            start_s,
            end_s,
            prob,
        };
        let words = words_from_tokens(&[
            span(" Ra", 0.08, 0.16, 0.9),
            span("dio", 0.16, 0.32, 0.5),
            span(" check", 0.40, 0.64, 0.8),
        ]);
        assert_eq!(words.len(), 2);
        assert!((words[0].prob - 0.7).abs() < 1e-6, "{words:?}");
        assert!((words[1].prob - 0.8).abs() < 1e-6, "{words:?}");
    }

    #[test]
    fn a_word_ending_in_the_unstable_tail_waits_for_the_next_pass() {
        let mut committer = WordCommitter::default();
        // 1.6 s of audio, 400 ms unstable tail: stable limit 1200.
        let first = committer.commit(
            1_200,
            false,
            &[
                word("fox", 100, 400),
                word("nine", 450, 800),
                word("what", 900, 1_300),
            ],
        );
        assert_eq!(
            first.iter().map(|w| w.text.as_str()).collect::<Vec<_>>(),
            ["fox", "nine"]
        );
        assert_eq!(committer.committed_text(), "fox nine");
        // Next pass: the tail re-recognises "what" (now stable) and adds "time".
        let second = committer.commit(
            1_700,
            false,
            &[
                word("fox", 100, 410),
                word("nine", 450, 790),
                word("what", 900, 1_300),
                word("time", 1_350, 1_900),
            ],
        );
        assert_eq!(
            second.iter().map(|w| w.text.as_str()).collect::<Vec<_>>(),
            ["what"]
        );
        assert_eq!(committer.committed_text(), "fox nine what");
        assert_eq!(second[0].index, 2);
    }

    #[test]
    fn re_recognised_words_are_anchored_by_position_not_committed_twice() {
        let mut committer = WordCommitter::default();
        committer.commit(
            2_000,
            false,
            &[word("radio", 0, 500), word("check", 520, 900)],
        );
        // The next pass drifts every timestamp by an encoder frame (80 ms,
        // past the 25 ms epsilon): still the same two words, nothing new.
        let again = committer.commit(
            2_000,
            false,
            &[word("radio", 80, 580), word("check", 600, 980)],
        );
        assert!(again.is_empty(), "{again:?}");
        // A third word past the committed prefix commits once.
        let more = committer.commit(
            2_000,
            false,
            &[
                word("radio", 0, 520),
                word("check", 540, 920),
                word("good", 950, 1_300),
            ],
        );
        assert_eq!(more.len(), 1);
        assert_eq!(more[0].text, "good");
        assert_eq!(committer.len(), 3);
        // A pass that lost a word (shorter hypothesis) commits nothing and
        // retracts nothing.
        let shorter = committer.commit(2_000, false, &[word("radio", 0, 520)]);
        assert!(shorter.is_empty());
        assert_eq!(committer.committed_text(), "radio check good");
    }

    #[test]
    fn a_word_in_the_tail_stops_the_pass_so_later_words_never_jump_the_queue() {
        let mut committer = WordCommitter::default();
        // Timestamps out of order at the tail (a TDT quirk): "three" ends in
        // the tail, "four" claims an earlier end — it must not commit ahead.
        let first = committer.commit(
            1_000,
            false,
            &[
                word("one", 0, 300),
                word("two", 320, 700),
                word("three", 720, 1_200),
                word("four", 800, 900),
            ],
        );
        assert_eq!(
            first.iter().map(|w| w.text.as_str()).collect::<Vec<_>>(),
            ["one", "two"]
        );
    }

    #[test]
    fn the_final_pass_commits_the_tail_and_output_times_stay_monotonic() {
        let mut committer = WordCommitter::default();
        committer.commit(1_000, false, &[word("alpha", 100, 600)]);
        // A final whose first word's start moved earlier than the last output
        // end is clamped forward; the tail word commits because is_final.
        let last = committer.commit(
            1_000,
            true,
            &[word("alpha", 90, 610), word("bravo", 550, 1_400)],
        );
        assert_eq!(last.len(), 1);
        assert_eq!(last[0].text, "bravo");
        assert_eq!(last[0].start_ms, 600, "clamped to the previous output end");
        assert!(last[0].end_ms > last[0].start_ms);
        assert_eq!(committer.committed_text(), "alpha bravo");
    }

    #[test]
    fn pieces_group_into_words_at_the_space_marker() {
        let span = |text: &str, start_s: f32, end_s: f32| TokenSpan {
            text: text.into(),
            start_s,
            end_s,
            prob: 1.0,
        };
        let tokens = vec![
            span("Ra", 0.08, 0.16),
            span("dio", 0.16, 0.32),
            span(" check", 0.40, 0.64),
            span(" good", 0.72, 0.88),
            span(".", 0.88, 0.88),
        ];
        let words = words_from_tokens(&tokens);
        assert_eq!(
            words,
            vec![
                word("Radio", 80, 320),
                word("check", 400, 640),
                word("good.", 720, 880),
            ]
        );
        assert!(words_from_tokens(&[]).is_empty());
    }

    #[test]
    fn a_standalone_space_marker_starts_the_next_word() {
        // SentencePiece writes "at 5 past" as `▁at`, `▁`, `5`, `▁past`.
        let span = |text: &str, start_s: f32, end_s: f32| TokenSpan {
            text: text.into(),
            start_s,
            end_s,
            prob: 1.0,
        };
        let tokens = vec![
            span(" at", 0.08, 0.24),
            span(" ", 0.32, 0.32),
            span("5", 0.32, 0.48),
            span(" past", 0.56, 0.80),
            span(",", 0.80, 0.80),
        ];
        let words = words_from_tokens(&tokens);
        assert_eq!(
            words,
            vec![
                word("at", 80, 240),
                word("5", 320, 480),
                word("past,", 560, 800)
            ]
        );
        let joined: Vec<&str> = words.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(
            joined.join(" "),
            crate::detokenise(tokens.iter().map(|t| t.text.as_str()))
        );
    }
}
