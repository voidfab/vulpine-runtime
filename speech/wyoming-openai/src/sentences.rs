//! Sentence splitting and bounded chunking for whole-buffer OpenAI-speech upstreams.

/// Maximum character length of one emitted speech chunk when a sentence has no terminal punctuation.
pub const MAX_CHUNK_CHARS: usize = 300;

const CJK_TERMINALS: &[char] = &['。', '！', '？', '．', '｡'];
const ASCII_CLAUSE_MARKS: &[char] = &[',', ';', ':'];
const CJK_OR_DASH_CLAUSE_MARKS: &[char] = &['，', '、', '；', '：', '—', '–'];
const CLOSERS: &[char] = &[
    '"', '\'', '\u{201D}', '\u{2019}', ')', ']', '}', '\u{00BB}', '\u{203A}', '」', '』', '》',
    '〉', '）', '】', '〕', '〗',
];
const QUOTE_CLOSERS: &[char] = &['"', '\'', '\u{201D}', '\u{2019}', '\u{00BB}', '」', '』'];

const PROTECTED_ABBREVS: &[&str] = &[
    "mr", "mrs", "ms", "mx", "dr", "prof", "sr", "jr", "sgt", "col", "sen", "gov", "lt", "maj",
    "capt", "cmdr", "cpl", "pvt", "adm", "hon", "supt", "esq", "messrs", "st", "mt", "ft", "ave",
    "blvd", "rd", "ln", "hwy", "inc", "ltd", "llc", "corp", "plc", "dept", "govt", "univ", "assn",
    "bros", "mfg", "intl", "natl", "etc", "vs", "viz", "cf", "ibid", "approx", "misc", "incl",
    "excl", "resp", "orig", "abbr", "attn", "mfr", "qty", "tbsp", "tsp", "jan", "feb", "apr",
    "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec", "mon", "tue", "tues", "wed", "thu",
    "thur", "thurs", "fri",
];

const AMBIGUOUS_ABBREVS: &[&str] = &[
    "no", "nos", "sat", "sun", "mar", "co", "ex", "op", "al", "ca", "ed", "eds", "min", "max",
    "est", "ch", "chap", "sec", "secs", "rep", "gen", "fig", "figs", "vol", "vols", "pp", "pg",
    "p", "ref", "refs", "std", "avg", "rev", "pres",
];

/// Splits `text` into speakable sentences bounded by [`MAX_CHUNK_CHARS`].
/// Single short sentences return as a 1-element `Vec`; empty or whitespace-only text returns empty.
#[must_use]
pub fn split_sentences(text: &str) -> Vec<String> {
    split_sentences_bounded(text, MAX_CHUNK_CHARS)
}

/// Splits `text` into speakable sentences, further chunking any sentence longer than `max_chars`.
#[must_use]
pub fn split_sentences_bounded(text: &str, max_chars: usize) -> Vec<String> {
    let max_chars = max_chars.max(1);
    let mut out = Vec::new();
    for raw in split_raw_sentences(text) {
        split_oversized(raw, max_chars, &mut out);
    }
    out
}

fn split_raw_sentences(text: &str) -> Vec<&str> {
    let text = text.trim();
    if text.is_empty() {
        return Vec::new();
    }
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut out = Vec::new();
    let mut seg_start = 0usize;
    let mut alnum_count = 0usize;
    let mut pos = 0usize;

    while pos < chars.len() {
        let (byte_idx, ch) = chars[pos];
        if ch == '\n' {
            push_trimmed(&mut out, &text[seg_start..byte_idx]);
            pos = skip_whitespace(&chars, pos + 1);
            seg_start = chars.get(pos).map_or(text.len(), |&(idx, _)| idx);
            alnum_count = 0;
            continue;
        }
        if CJK_TERMINALS.contains(&ch) {
            let mut end = pos + 1;
            while end < chars.len() && is_terminal_run_char(chars[end].1) {
                end += 1;
            }
            let (end, _) = absorb_closers(&chars, end);
            let cut = chars.get(end).map_or(text.len(), |&(idx, _)| idx);
            if alnum_count >= 1 {
                push_trimmed(&mut out, &text[seg_start..cut]);
                pos = skip_whitespace(&chars, end);
                seg_start = chars.get(pos).map_or(text.len(), |&(idx, _)| idx);
                alnum_count = 0;
            } else {
                pos = end;
            }
            continue;
        }
        if matches!(ch, '.' | '!' | '?') {
            let mut run_end = pos + 1;
            while run_end < chars.len() && matches!(chars[run_end].1, '.' | '!' | '?') {
                run_end += 1;
            }
            let run_len = run_end - pos;
            let has_bang_or_q = chars[pos..run_end]
                .iter()
                .any(|&(_, c)| matches!(c, '!' | '?'));
            let (end, absorbed_quote) = absorb_closers(&chars, run_end);
            if end == chars.len() {
                break;
            }
            if chars[end].1.is_whitespace() {
                let next_pos = skip_whitespace(&chars, end);
                let next_ch = chars.get(next_pos).map(|&(_, c)| c);
                let should_split = match next_ch {
                    None => true,
                    Some(next) if has_bang_or_q => {
                        alnum_count >= 1 && !(absorbed_quote && next.is_lowercase())
                    }
                    Some(next) if run_len >= 2 => alnum_count >= 2 && !next.is_lowercase(),
                    Some(next) => {
                        alnum_count >= 2
                            && !next.is_lowercase()
                            && !is_protected_abbrev(
                                &text[seg_start..byte_idx],
                                next.is_ascii_digit(),
                            )
                    }
                };
                if should_split {
                    let cut = chars[end].0;
                    push_trimmed(&mut out, &text[seg_start..cut]);
                    pos = next_pos;
                    seg_start = chars.get(pos).map_or(text.len(), |&(idx, _)| idx);
                    alnum_count = 0;
                    continue;
                }
            }
            pos = end;
            continue;
        }
        if ch.is_alphanumeric() {
            alnum_count += 1;
        }
        pos += 1;
    }

    if seg_start < text.len() {
        push_trimmed(&mut out, &text[seg_start..]);
    }
    out
}

fn push_trimmed<'a>(out: &mut Vec<&'a str>, slice: &'a str) {
    let trimmed = slice.trim();
    if !trimmed.is_empty() {
        out.push(trimmed);
    }
}

fn is_terminal_run_char(ch: char) -> bool {
    CJK_TERMINALS.contains(&ch) || matches!(ch, '.' | '!' | '?')
}

fn absorb_closers(chars: &[(usize, char)], mut pos: usize) -> (usize, bool) {
    let mut absorbed_quote = false;
    while pos < chars.len() && CLOSERS.contains(&chars[pos].1) {
        if QUOTE_CLOSERS.contains(&chars[pos].1) {
            absorbed_quote = true;
        }
        pos += 1;
    }
    (pos, absorbed_quote)
}

fn skip_whitespace(chars: &[(usize, char)], mut pos: usize) -> usize {
    while pos < chars.len() && chars[pos].1.is_whitespace() {
        pos += 1;
    }
    pos
}

fn is_protected_abbrev(before_dot: &str, next_is_digit: bool) -> bool {
    let raw = before_dot.split_whitespace().next_back().unwrap_or("");
    let token = raw.trim_start_matches(|c: char| !c.is_ascii_alphabetic());
    if token.is_empty() {
        return false;
    }
    let lower = token.to_ascii_lowercase();
    if lower.len() == 1 {
        return true;
    }
    if lower.contains('.') {
        let parts: Vec<&str> = lower.split('.').collect();
        if parts.len() >= 2
            && parts.iter().all(|part| {
                !part.is_empty() && part.len() <= 2 && part.bytes().all(|b| b.is_ascii_alphabetic())
            })
        {
            return true;
        }
    }
    if PROTECTED_ABBREVS.contains(&lower.as_str()) {
        return true;
    }
    next_is_digit && AMBIGUOUS_ABBREVS.contains(&lower.as_str())
}

fn split_oversized(sentence: &str, max_chars: usize, out: &mut Vec<String>) {
    let mut rest = sentence.trim();
    while !rest.is_empty() {
        // The first chunk and the character after it: never the whole remainder, or one long run costs its square.
        let chars: Vec<(usize, char)> = rest
            .char_indices()
            .take(max_chars.saturating_add(1))
            .collect();
        let Some(&(limit_byte, _)) = chars.get(max_chars) else {
            out.push(rest.to_string());
            return;
        };
        let clause_floor = max_chars / 3;
        let word_floor = max_chars / 4;

        let mut clause_cut = None;
        let mut word_cut = None;
        let mut any_word_cut = None;

        for (ci, &(idx, ch)) in chars.iter().take(max_chars).enumerate() {
            if ci >= clause_floor
                && ((ASCII_CLAUSE_MARKS.contains(&ch)
                    && chars
                        .get(ci + 1)
                        .is_some_and(|&(_, next)| next.is_whitespace()))
                    || CJK_OR_DASH_CLAUSE_MARKS.contains(&ch))
            {
                clause_cut = Some(idx + ch.len_utf8());
            }
            if ch.is_whitespace() && idx > 0 {
                any_word_cut = Some(idx);
                if ci >= word_floor {
                    word_cut = Some(idx);
                }
            }
        }

        let cut = clause_cut
            .or(word_cut)
            .or(any_word_cut)
            .unwrap_or(limit_byte);
        let head = rest[..cut].trim();
        if !head.is_empty() {
            out.push(head.to_string());
        }
        rest = rest[cut..].trim_start();
    }
}

#[cfg(test)]
mod tests {
    use super::{split_sentences, split_sentences_bounded};

    #[test]
    fn single_and_empty_inputs_preserve_one_or_zero_chunks() {
        assert!(split_sentences("   \n\t ").is_empty());
        assert_eq!(split_sentences("Hardpoint check."), ["Hardpoint check."]);
        assert_eq!(
            split_sentences("Three chunks, please."),
            ["Three chunks, please."]
        );
        assert_eq!(split_sentences("Wait... really?"), ["Wait... really?"]);
    }

    #[test]
    fn multi_sentence_abbreviations_decimals_quotes_and_cjk() {
        assert_eq!(
            split_sentences("First sentence. Second sentence! Third sentence?"),
            ["First sentence.", "Second sentence!", "Third sentence?"]
        );
        assert_eq!(
            split_sentences(
                "Dr. Smith went to St. Louis on Jan. 5. He paid $3.14 at 4 p.m. today."
            ),
            [
                "Dr. Smith went to St. Louis on Jan. 5.",
                "He paid $3.14 at 4 p.m. today."
            ]
        );
        assert_eq!(
            split_sentences("Visit example.com for Fig. 2 and No. 5. Then read more!"),
            ["Visit example.com for Fig. 2 and No. 5.", "Then read more!"]
        );
        assert_eq!(
            split_sentences("He said \"Hello!\" She waved. \"Wait!\" she whispered."),
            [
                "He said \"Hello!\"",
                "She waved.",
                "\"Wait!\" she whispered."
            ]
        );
        assert_eq!(
            split_sentences("1. Buy milk. 2. Walk dog."),
            ["1. Buy milk.", "2. Walk dog."]
        );
        assert_eq!(
            split_sentences("你好。今天天气很好！我们走吧？"),
            ["你好。", "今天天气很好！", "我们走吧？"]
        );
    }

    #[test]
    fn bounded_chunking_splits_run_on_sentences_without_mid_word_cuts() {
        let long = "alpha beta gamma, delta epsilon zeta, eta theta iota kappa lambda";
        let chunks = split_sentences_bounded(long, 30);
        assert!(chunks.len() >= 3, "{chunks:?}");
        for chunk in &chunks {
            assert!(chunk.chars().count() <= 30, "{chunk:?}");
        }
        assert_eq!(chunks.join(" "), long);

        let solid = "a".repeat(25);
        let hard = split_sentences_bounded(&solid, 10);
        assert_eq!(hard, ["aaaaaaaaaa", "aaaaaaaaaa", "aaaaa"]);
        assert_eq!(split_sentences_bounded(&"a".repeat(10), 10).len(), 1);
    }

    /// One long run costs its length, not its square: eight times the text may take a little over eight times as long,
    /// where the square would take 64.
    #[test]
    fn one_long_run_is_split_in_linear_time() {
        let time = |chars: usize| {
            let text = "é".repeat(chars);
            (0..5)
                .map(|_| {
                    let start = std::time::Instant::now();
                    let chunks = split_sentences(&text);
                    let took = start.elapsed();
                    assert_eq!(chunks.len(), chars.div_ceil(super::MAX_CHUNK_CHARS));
                    took
                })
                .min()
                .unwrap()
        };
        let (short, long) = (time(64 * 1024), time(512 * 1024));
        assert!(
            long < short * 24,
            "{short:?} for 64 Ki, {long:?} for 512 Ki"
        );
    }
}
