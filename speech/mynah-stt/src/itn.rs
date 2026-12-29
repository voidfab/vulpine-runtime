//! The numbers pass: Nemotron's spelled-out numbers as digits.
//!
//! Nemotron has no inverse text normalization: it writes "seven forty four PM" and "ninety five" where other recognizers
//! (Parakeet v3, for one) write digits. A final goes through this pass before the wire, so a client reads one form. It is small on purpose, a few rules a reader can check:
//!
//! - a run of number words (no punctuation inside it) is read as cardinals, greedily: "seven thirty one" is 7 then 31,
//!   "two thousand twenty six" is 2026;
//! - an hour and a minute ("seven forty four", "nine oh five") are a clock time, `7:44`, and an `am`/`pm` after any
//!   time joins it as `am`/`pm`;
//! - "twenty twenty six" and "nineteen eighty four" are years; three or more single digits are one digit string
//!   ("one two three" is `123`);
//! - a number from ten up becomes digits; a lone one-word number under ten stays a word ("the one I want", "Fox Nine"),
//!   unless a unit follows it ("ten minutes" is `10 minutes`; "nine percent" is `9%`);
//! - an ordinal after a month is a dated ordinal: "September third" is `September 3rd`.
//!
//! Everything else, the whitespace and the punctuation around a number included, is left as it came.

/// `text` with its spelled-out numbers written as digits.
#[must_use]
pub fn digits(text: &str) -> String {
    let (head, tokens) = tokenize(text);
    let mut out = String::with_capacity(text.len());
    out.push_str(head);
    let mut i = 0;
    while i < tokens.len() {
        let after_month = i > 0 && is_month(&tokens[i - 1]) && tokens[i - 1].trail.is_empty();
        let dated = if after_month {
            ordinal(&tokens[i..])
        } else {
            None
        };
        let rewrite = dated.or_else(|| number_run(&tokens[i..]));
        match rewrite {
            Some(Rewrite { text, used, trail }) => {
                let last = &tokens[i + used - 1];
                out.push_str(tokens[i].lead);
                out.push_str(&text);
                out.push_str(trail.unwrap_or(last.trail));
                out.push_str(last.space);
                i += used;
            }
            None => {
                out.push_str(tokens[i].whole);
                out.push_str(tokens[i].space);
                i += 1;
            }
        }
    }
    out
}

/// One whitespace-separated token: its leading punctuation, its core (from the first letter or digit to the last),
/// its trailing punctuation, and the whitespace after it.
#[derive(Debug, Clone, Copy)]
struct Token<'t> {
    whole: &'t str,
    lead: &'t str,
    core: &'t str,
    trail: &'t str,
    space: &'t str,
}

/// The leading whitespace, then the tokens.
fn tokenize(text: &str) -> (&str, Vec<Token<'_>>) {
    let start = text.len() - text.trim_start().len();
    let (head, mut rest) = text.split_at(start);
    let mut tokens = Vec::new();
    while !rest.is_empty() {
        let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
        let (whole, after) = rest.split_at(end);
        let gap = after.len() - after.trim_start().len();
        let (space, next) = after.split_at(gap);
        let core_start = whole.find(char::is_alphanumeric).unwrap_or(whole.len());
        let core_end = whole.rfind(char::is_alphanumeric).map_or(core_start, |at| {
            at + whole[at..].chars().next().map_or(0, char::len_utf8)
        });
        tokens.push(Token {
            whole,
            lead: &whole[..core_start],
            core: &whole[core_start..core_end.max(core_start)],
            trail: &whole[core_end.max(core_start)..],
            space,
        });
        rest = next;
    }
    (head, tokens)
}

/// One spoken number word.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Word {
    Ones(u64),
    Oh,
    Teen(u64),
    Tens(u64),
    Hundred,
    Scale(u64),
    And,
}

fn word(lower: &str) -> Option<Word> {
    const ONES: [&str; 10] = [
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    ];
    const TEENS: [&str; 10] = [
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
    ];
    const TENS: [&str; 8] = [
        "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    ];
    let index = |list: &[&str]| {
        list.iter()
            .position(|w| *w == lower)
            .and_then(|at| u64::try_from(at).ok())
    };
    if let Some(n) = index(&ONES) {
        return Some(Word::Ones(n));
    }
    if let Some(n) = index(&TEENS) {
        return Some(Word::Teen(10 + n));
    }
    if let Some(n) = index(&TENS) {
        return Some(Word::Tens(20 + 10 * n));
    }
    match lower {
        "oh" => Some(Word::Oh),
        "hundred" => Some(Word::Hundred),
        "thousand" => Some(Word::Scale(1_000)),
        "million" => Some(Word::Scale(1_000_000)),
        "and" => Some(Word::And),
        _ => None,
    }
}

/// A token's number words (a hyphenated "forty-four" is two), or `None` when any part is not one.
fn words(token: &Token<'_>) -> Option<Vec<Word>> {
    if token.core.is_empty() {
        return None;
    }
    token
        .core
        .split('-')
        .map(|part| word(&part.to_lowercase()))
        .collect()
}

/// How a number was said, which decides how it may be written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Shape {
    /// One word under ten: "seven", "zero".
    Digit,
    /// "ten" to "nineteen", a tens word, or a tens word and a digit: "forty four".
    TwoDigit,
    /// "oh" and a digit: "oh five".
    OhDigit,
    /// With "hundred", "thousand" or "million".
    Long,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Number {
    value: u64,
    shape: Shape,
}

impl Number {
    fn is_hour(self) -> bool {
        (1..=12).contains(&self.value) && matches!(self.shape, Shape::Digit | Shape::TwoDigit)
    }

    fn is_minute(self) -> bool {
        match self.shape {
            Shape::TwoDigit => (10..=59).contains(&self.value),
            Shape::OhDigit => true,
            Shape::Digit | Shape::Long => false,
        }
    }

    fn is_short_digit(self) -> bool {
        matches!(self.shape, Shape::Digit | Shape::OhDigit)
    }

    /// The number's digits; "oh five" keeps its zero.
    fn written(self) -> String {
        match self.shape {
            Shape::OhDigit => format!("0{}", self.value),
            Shape::Digit | Shape::TwoDigit | Shape::Long => self.value.to_string(),
        }
    }
}

/// One number from the front of `words`, and how many words it took.
fn number(words: &[Word]) -> Option<(Number, usize)> {
    match *words.first()? {
        Word::Oh => match words.get(1) {
            Some(Word::Ones(digit @ 1..=9)) => Some((
                Number {
                    value: *digit,
                    shape: Shape::OhDigit,
                },
                2,
            )),
            _ => None,
        },
        Word::Ones(0) => Some((
            Number {
                value: 0,
                shape: Shape::Digit,
            },
            1,
        )),
        Word::Ones(_) | Word::Teen(_) | Word::Tens(_) => Some(cardinal(words)),
        Word::Hundred | Word::Scale(_) | Word::And => None,
    }
}

/// A cardinal from the front of `words` (whose first word is a digit, a teen or a tens word), read greedily.
fn cardinal(words: &[Word]) -> (Number, usize) {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Last {
        Start,
        Ones,
        Teen,
        Tens,
        TensOnes,
        Hundred,
        Scale,
        And,
    }
    let (mut total, mut group, mut last) = (0u64, 0u64, Last::Start);
    let (mut group_hundred, mut smallest_scale, mut long) = (false, u64::MAX, false);
    let mut used = 0;
    while let Some(&next) = words.get(used) {
        let opens_group = matches!(last, Last::Start | Last::Hundred | Last::Scale | Last::And);
        let after_value = matches!(last, Last::Ones | Last::Teen | Last::Tens | Last::TensOnes);
        last = match next {
            Word::Ones(digit) if digit > 0 && opens_group => {
                group += digit;
                Last::Ones
            }
            Word::Ones(digit) if digit > 0 && last == Last::Tens => {
                group += digit;
                Last::TensOnes
            }
            Word::Teen(value) if opens_group => {
                group += value;
                Last::Teen
            }
            Word::Tens(value) if opens_group => {
                group += value;
                Last::Tens
            }
            Word::Hundred if after_value && !group_hundred && group < 100 => {
                group *= 100;
                group_hundred = true;
                long = true;
                Last::Hundred
            }
            Word::Scale(scale)
                if (after_value || last == Last::Hundred)
                    && group > 0
                    && scale < smallest_scale =>
            {
                total += group * scale;
                group = 0;
                group_hundred = false;
                smallest_scale = scale;
                long = true;
                Last::Scale
            }
            Word::And
                if matches!(last, Last::Hundred | Last::Scale)
                    && matches!(
                        words.get(used + 1),
                        Some(Word::Ones(1..) | Word::Teen(_) | Word::Tens(_))
                    ) =>
            {
                Last::And
            }
            _ => break,
        };
        used += 1;
    }
    let shape = match (long, last, used) {
        (false, Last::Ones, 1) => Shape::Digit,
        (false, Last::Teen | Last::Tens, 1) | (false, Last::TensOnes, 2) => Shape::TwoDigit,
        _ => Shape::Long,
    };
    (
        Number {
            value: total + group,
            shape,
        },
        used,
    )
}

/// What replaces `used` tokens: the written text, and the trailing punctuation to keep (`None`: the last token's).
#[derive(Debug, PartialEq, Eq)]
struct Rewrite<'t> {
    text: String,
    used: usize,
    trail: Option<&'t str>,
}

/// The numbers at the front of `tokens`, rewritten; `None` leaves the first token as it came.
fn number_run<'t>(tokens: &[Token<'t>]) -> Option<Rewrite<'t>> {
    // The tokens a run may span: number words, nothing between them but whitespace.
    let mut spans: Vec<(usize, usize)> = Vec::new(); // (token index, words up to and including it)
    let mut all = Vec::new();
    for (at, token) in tokens.iter().enumerate() {
        let joined = at == 0 || (tokens[at - 1].trail.is_empty() && token.lead.is_empty());
        let Some(found) = words(token).filter(|_| joined) else {
            break;
        };
        all.extend(found);
        spans.push((at, all.len()));
    }
    let mut numbers = Vec::new();
    let mut taken = 0;
    while let Some((found, used)) = number(&all[taken..]) {
        numbers.push(found);
        taken += used;
    }
    // Only whole tokens: back off to the last token the numbers used up, and read again up to it.
    let (whole_tokens, whole_words) = spans
        .iter()
        .take_while(|(_, upto)| *upto <= taken)
        .last()
        .map_or((0, 0), |(at, upto)| (at + 1, *upto));
    if whole_tokens == 0 {
        return None;
    }
    if whole_words < taken {
        numbers.clear();
        let mut taken = 0;
        while let Some((found, used)) = number(&all[taken..whole_words]) {
            numbers.push(found);
            taken += used;
        }
    }
    let run = &tokens[..whole_tokens];
    let attached = run.last().is_some_and(|last| last.trail.is_empty());
    let after = &tokens[whole_tokens..];
    let clock_mark = attached.then(|| meridiem(after)).flatten();
    let next = attached
        .then(|| after.first())
        .flatten()
        .map(|t| t.core.to_lowercase());
    let percent = next.as_deref() == Some("percent");
    let unit = next.as_deref().is_some_and(|word| UNITS.contains(&word));

    let with_meridiem = |text: String| match clock_mark {
        Some((mark, used, trail)) => Rewrite {
            text: format!("{text} {mark}"),
            used: whole_tokens + used,
            trail: Some(trail),
        },
        None => Rewrite {
            text,
            used: whole_tokens,
            trail: None,
        },
    };
    match numbers.as_slice() {
        [hour, minute] if hour.is_hour() && minute.is_minute() => {
            Some(with_meridiem(format!("{}:{:02}", hour.value, minute.value)))
        }
        [hour] if hour.is_hour() && clock_mark.is_some() => {
            Some(with_meridiem(hour.value.to_string()))
        }
        [century, year]
            if century.shape == Shape::TwoDigit
                && (11..=20).contains(&century.value)
                && (year.shape == Shape::TwoDigit || year.shape == Shape::OhDigit) =>
        {
            Some(Rewrite {
                text: format!("{}{:02}", century.value, year.value),
                used: whole_tokens,
                trail: None,
            })
        }
        many if many.len() >= 3 && many.iter().all(|n| n.is_short_digit()) => Some(Rewrite {
            text: many.iter().map(|n| n.written()).collect(),
            used: whole_tokens,
            trail: None,
        }),
        [one] if one.shape == Shape::Digit && !percent && !unit => None,
        many if percent => Some(Rewrite {
            text: format!("{}%", written(many)),
            used: whole_tokens + 1,
            trail: None,
        }),
        many => Some(Rewrite {
            text: written(many),
            used: whole_tokens,
            trail: None,
        }),
    }
}

fn written(numbers: &[Number]) -> String {
    numbers
        .iter()
        .map(|n| n.written())
        .collect::<Vec<_>>()
        .join(" ")
}

/// The words after which even a lone small number is a quantity.
const UNITS: [&str; 22] = [
    "second", "seconds", "minute", "minutes", "hour", "hours", "day", "days", "week", "weeks",
    "month", "months", "year", "years", "degree", "degrees", "percent", "mile", "miles", "dollars",
    "pounds", "feet",
];

/// `am` or `pm` at the front of `tokens` ("PM", "p.m.", "a m"): the mark, the tokens it took and the trailing
/// punctuation to keep (an abbreviation's own dot dropped).
fn meridiem<'t>(tokens: &[Token<'t>]) -> Option<(&'static str, usize, &'t str)> {
    let first = tokens.first()?;
    let mark = |letter: &str| match letter {
        "a" => Some("am"),
        "p" => Some("pm"),
        _ => None,
    };
    let lower = first.core.to_lowercase();
    match lower.as_str() {
        "am" | "pm" => Some((mark(&lower[..1])?, 1, first.trail)),
        "a.m" | "p.m" => Some((
            mark(&lower[..1])?,
            1,
            first.trail.strip_prefix('.').unwrap_or(first.trail),
        )),
        "a" | "p" if first.trail.is_empty() => {
            let second = tokens
                .get(1)
                .filter(|t| t.lead.is_empty() && t.core.eq_ignore_ascii_case("m"))?;
            Some((mark(&lower)?, 2, second.trail))
        }
        _ => None,
    }
}

const MONTHS: [&str; 12] = [
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
];

fn is_month(token: &Token<'_>) -> bool {
    MONTHS.contains(&token.core.to_lowercase().as_str())
}

/// A dated ordinal at the front of `tokens` (after a month): "third" is `3rd`, "twenty first" `21st`.
fn ordinal<'t>(tokens: &[Token<'t>]) -> Option<Rewrite<'t>> {
    const ORDINALS: [&str; 19] = [
        "first",
        "second",
        "third",
        "fourth",
        "fifth",
        "sixth",
        "seventh",
        "eighth",
        "ninth",
        "tenth",
        "eleventh",
        "twelfth",
        "thirteenth",
        "fourteenth",
        "fifteenth",
        "sixteenth",
        "seventeenth",
        "eighteenth",
        "nineteenth",
    ];
    let place = |lower: &str| -> Option<u64> {
        match lower {
            "twentieth" => Some(20),
            "thirtieth" => Some(30),
            _ => ORDINALS
                .iter()
                .position(|w| *w == lower)
                .and_then(|at| u64::try_from(at + 1).ok()),
        }
    };
    let first = tokens.first()?;
    let lower = first.core.to_lowercase();
    let (day, used) = if let Some(day) = place(&lower) {
        (day, 1)
    } else if let Some((tens, ones)) = lower.split_once('-') {
        match (word(tens), place(ones)) {
            (Some(Word::Tens(tens @ (20 | 30))), Some(ones @ 1..=9)) => (tens + ones, 1),
            _ => return None,
        }
    } else {
        let Some(Word::Tens(tens @ (20 | 30))) = word(&lower) else {
            return None;
        };
        let second = tokens
            .get(1)
            .filter(|t| first.trail.is_empty() && t.lead.is_empty())?;
        let ones = place(&second.core.to_lowercase()).filter(|ones| (1..=9).contains(ones))?;
        (tens + ones, 2)
    };
    let suffix = match (day % 100, day % 10) {
        (11..=13, _) => "th",
        (_, 1) => "st",
        (_, 2) => "nd",
        (_, 3) => "rd",
        _ => "th",
    };
    Some(Rewrite {
        text: format!("{day}{suffix}"),
        used,
        trail: None,
    })
}

#[cfg(test)]
mod tests {
    use super::digits;

    #[track_caller]
    fn check(spoken: &str, written: &str) {
        assert_eq!(digits(spoken), written, "spoken: {spoken:?}");
    }

    #[test]
    fn numbers_from_ten_up_become_digits() {
        check(
            "Lines seventy five to eighty two are blank.",
            "Lines 75 to 82 are blank.",
        );
        check(
            "The timer runs for twelve minutes.",
            "The timer runs for 12 minutes.",
        );
        check("one hundred and five", "105");
        check("two thousand twenty six", "2026");
        check("three hundred thousand", "300000");
        check("forty-four", "44");
    }

    #[test]
    fn a_lone_small_number_stays_a_word() {
        check("the one I want", "the one I want");
        check("Fox Nine gateway", "Fox Nine gateway");
        check("Oh, that one.", "Oh, that one.");
        check("no one is home", "no one is home");
    }

    #[test]
    fn a_small_number_before_a_unit_becomes_digits() {
        check(
            "The timer runs for ten minutes.",
            "The timer runs for 10 minutes.",
        );
        check("wait five seconds", "wait 5 seconds");
        check("about a nine percent share", "about a 9% share");
        check("it is three degrees", "it is 3 degrees");
    }

    #[test]
    fn clock_times_take_a_colon() {
        check(
            "The train is at six fifty two PM today.",
            "The train is at 6:52 pm today.",
        );
        check(
            "Four forty five PM on platform two.",
            "4:45 pm on platform two.",
        );
        check("It is twelve sixteen AM Monday", "It is 12:16 am Monday");
        check("at twelve thirty six a.m. Monday", "at 12:36 am Monday");
        check("nine oh five pm.", "9:05 pm.");
        check(
            "the shop opens at nine AM daily",
            "the shop opens at 9 am daily",
        );
    }

    #[test]
    fn am_is_a_clock_word_only_after_a_number() {
        check("the bus leaves at seven", "the bus leaves at seven");
        check("at seven thirty", "at 7:30");
        check("eleven fifteen a m three", "11:15 am three");
    }

    #[test]
    fn years_and_digit_runs() {
        check("in twenty twenty six", "in 2026");
        check("twenty oh nine", "2009");
        check("test one two three.", "test 123.");
        check("code six seven", "code 6 7");
    }

    #[test]
    fn a_month_takes_an_ordinal_as_digits() {
        check("Monday, October third", "Monday, October 3rd");
        check("on May twenty first.", "on May 21st.");
        check("the third time", "the third time");
    }

    #[test]
    fn punctuation_breaks_a_run_and_stays_put() {
        check("two, three, four.", "two, three, four.");
        check("sixty four, ninety six", "64, 96");
        check("\"Twelve\" minutes", "\"12\" minutes");
    }

    #[test]
    fn text_without_numbers_is_unchanged() {
        for text in [
            "",
            "Turn on the kitchen lights.",
            "  spaced   out  ",
            "Ünïcode wörds",
        ] {
            check(text, text);
        }
    }
}
