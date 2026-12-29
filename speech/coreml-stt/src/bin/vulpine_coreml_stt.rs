// Copyright (c) The Vulpine authors. Licensed under MIT OR Apache-2.0 (see the
// workspace `license` field).
//
//! `vulpine-coreml-stt` — CLI around the CoreML Parakeet v3 runner.
//!
//! ```text
//! vulpine-coreml-stt --bundle <dir> transcribe <wav...> [--json]
//! vulpine-coreml-stt --bundle <dir> serve
//! vulpine-coreml-stt --bundle <dir> partials <wav...> [--interval-ms 500] [--texts] [--ticks] [--json]
//! vulpine-coreml-stt --bundle <dir> placement
//! vulpine-coreml-stt --bundle <dir> bench --clip <wav> [--warm 5]
//! vulpine-coreml-stt --bundle <dir> warm-gap --clip <wav> [--n 20] [--idle-ms 10000]
//! ```
//!
//! Peak resident set is measured from outside, with `/usr/bin/time -l`.

#[cfg(target_os = "macos")]
use std::path::{Path, PathBuf};
use std::process::ExitCode;
#[cfg(target_os = "macos")]
use std::time::Instant;

#[cfg(target_os = "macos")]
use anyhow::{bail, Context, Result};

#[cfg(not(target_os = "macos"))]
fn main() -> ExitCode {
    eprintln!("vulpine-coreml-stt needs CoreML; macOS only");
    ExitCode::FAILURE
}

#[cfg(target_os = "macos")]
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e:#}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(target_os = "macos")]
fn run() -> Result<()> {
    use coreml_stt::{ComputeUnits, Recognizer, TranscribeOptions};

    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut bundle: Option<PathBuf> = None;
    let mut units = ComputeUnits::CpuAndNeuralEngine;
    let mut rest: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--bundle" => {
                i += 1;
                bundle = Some(PathBuf::from(
                    args.get(i).context("--bundle needs a directory")?,
                ));
            }
            "--compute-units" => {
                i += 1;
                units = ComputeUnits::parse(args.get(i).context("--compute-units needs a value")?)?;
            }
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            other => rest.push(other.to_string()),
        }
        i += 1;
    }
    let bundle = bundle.context("--bundle <dir> is required")?;
    let cmd = rest.first().cloned().unwrap_or_default();

    match cmd.as_str() {
        "transcribe" => {
            let json = rest.iter().any(|a| a == "--json");
            // Gap repair is ON by default on the
            // offline path; `--seam-gap-repair` is still accepted (it now
            // only says the default out loud) and `--no-seam-gap-repair` is
            // the merge-only baseline. Silence alignment stays off.
            let opts = TranscribeOptions {
                seam_gap_repair: !rest.iter().any(|a| a == "--no-seam-gap-repair"),
                silence_aligned_windows: rest.iter().any(|a| a == "--silence-aligned-windows"),
                zero_token_retry: rest.iter().any(|a| a == "--zero-token-retry"),
                ..Default::default()
            };
            let wavs: Vec<&String> = rest[1..].iter().filter(|a| !a.starts_with("--")).collect();
            if wavs.is_empty() {
                bail!("transcribe needs at least one wav");
            }
            let t0 = Instant::now();
            let mut rec = Recognizer::load(&bundle, units)?;
            let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
            if !json {
                eprintln!(
                    "loaded in {load_ms:.1} ms (compute_units={})",
                    units.as_str()
                );
            }
            for w in wavs {
                let path = Path::new(w);
                let pcm = read_wav_16k_mono(path)?;
                let audio_s = pcm.len() as f64 / 16_000.0;
                let t = Instant::now();
                let (tr, long_form) = rec.transcribe_long_form(&pcm, &opts)?;
                let wall_ms = t.elapsed().as_secs_f64() * 1000.0;
                if json {
                    let row = serde_json::json!({
                        "file": w,
                        "audio_s": audio_s,
                        "wall_ms": wall_ms,
                        "text": tr.text,
                        "n_tokens": tr.tokens.len(),
                        "seam_gap_repair": opts.seam_gap_repair,
                        "silence_aligned_windows": opts.silence_aligned_windows,
                        "zero_token_retry": opts.zero_token_retry,
                        "long_form": long_form,
                        "tokens": tr.tokens,
                    });
                    println!("{}", serde_json::to_string(&row)?);
                } else {
                    println!("{w}\t{:.1} ms\t{}", wall_ms, tr.text);
                }
            }
        }
        "partials" => {
            // Replay: pretend the clip is an open segment, run the
            // recogniser over the audio so far every `--interval-ms`, commit
            // words that end inside the stable part (`--stable-tail-ms` from
            // the slice end), then judge the committed
            // stream against the final recognition of the whole clip.
            use coreml_stt::{words_from_tokens, WordCommitter};
            let json = rest.iter().any(|a| a == "--json");
            let interval_ms: usize = flag_value(&rest, "--interval-ms")
                .unwrap_or_else(|| "500".into())
                .parse()
                .context("--interval-ms needs an integer")?;
            if interval_ms == 0 {
                bail!("--interval-ms must be positive");
            }
            let tails: Vec<usize> = flag_value(&rest, "--stable-tail-ms")
                .unwrap_or_else(|| "400".into())
                .split(',')
                .map(|value| value.trim().parse::<usize>())
                .collect::<Result<_, _>>()
                .context("--stable-tail-ms needs integers (comma-separated for a sweep)")?;
            // `--first-tick-ms` puts the first tick
            // where the live segmenter's does (pre-roll + min segment, not one
            // interval in) and `--texts` adds each tick's committed prefix,
            // the first non-empty one and the
            // final text to the --json row.
            let first_tick_ms: usize = flag_value(&rest, "--first-tick-ms")
                .map(|v| v.parse::<usize>())
                .transpose()
                .context("--first-tick-ms needs an integer")?
                .unwrap_or(interval_ms);
            let texts = rest.iter().any(|a| a == "--texts");
            // `--ticks` adds `ticks_detail`, one text-free
            // object per tick — the recognised words, the last word's gap to
            // the slice edge (the gateway's `last_word_gap_ms`), the
            // committed and newly committed counts.
            let ticks_detail_on = rest.iter().any(|a| a == "--ticks");
            // `--min-word-prob 0,0.5,0.7,0.85` sweeps the
            // committer's confidence holdback; each row then names its tau
            // and adds `contradicted_words` (committed words the final
            // recognition disagrees with at the same position, or has no
            // word for) and `commit_delay_ms` (per committed word: the tick
            // that committed it minus the word's end). The tick
            // recognitions are shared by every tail and tau of a clip.
            let taus: Option<Vec<f32>> = flag_value(&rest, "--min-word-prob")
                .map(|v| {
                    v.split(',')
                        .map(|value| value.trim().parse::<f32>())
                        .collect::<Result<Vec<_>, _>>()
                })
                .transpose()
                .context("--min-word-prob needs numbers (comma-separated for a sweep)")?;
            if let Some(bad) = taus
                .iter()
                .flatten()
                .find(|tau| !(0.0..=1.0).contains(*tau))
            {
                bail!("--min-word-prob {bad} is not a probability");
            }
            let wavs: Vec<&String> = rest[1..]
                .iter()
                .enumerate()
                .filter(|(index, a)| {
                    !a.starts_with("--")
                        && !matches!(
                            rest[1..].get(index.wrapping_sub(1)).map(String::as_str),
                            Some("--interval-ms")
                                | Some("--stable-tail-ms")
                                | Some("--first-tick-ms")
                                | Some("--min-word-prob")
                        )
                })
                .map(|(_, a)| a)
                .collect();
            if wavs.is_empty() {
                bail!("partials needs at least one wav");
            }
            let mut rec = Recognizer::load(&bundle, units)?;
            let step = interval_ms
                .checked_mul(16)
                .context("--interval-ms overflows sample count")?;
            for w in wavs {
                let pcm = read_wav_16k_mono(Path::new(w))?;
                let audio_ms = pcm.len() / 16;
                let t = Instant::now();
                let final_tr = rec.transcribe(&pcm)?;
                let final_ms = t.elapsed().as_secs_f64() * 1000.0;
                let final_words = words_from_tokens(&final_tr.tokens);
                // Every tick's recognition once: (slice end ms, words).
                let mut recognise_ms: Vec<f64> = Vec::new();
                let mut tick_words: Vec<(u64, Vec<coreml_stt::TimedWord>)> = Vec::new();
                let mut end = first_tick_ms.saturating_mul(16).max(16);
                while end < pcm.len() {
                    let t = Instant::now();
                    let tr = rec.transcribe(&pcm[..end])?;
                    recognise_ms.push(t.elapsed().as_secs_f64() * 1000.0);
                    tick_words.push(((end / 16) as u64, words_from_tokens(&tr.tokens)));
                    let next_end = end.saturating_add(step);
                    if next_end == end {
                        break;
                    }
                    end = next_end;
                }
                let sweep: Vec<(usize, Option<f32>)> = tails
                    .iter()
                    .flat_map(|&tail| match &taus {
                        Some(taus) => taus.iter().map(|&tau| (tail, Some(tau))).collect(),
                        None => vec![(tail, None)],
                    })
                    .collect();
                for (tail, tau) in sweep {
                    let mut committer = WordCommitter::with_min_word_prob(tau.unwrap_or(0.0));
                    let mut ticks = 0usize;
                    let mut first_commit_ms: Option<usize> = None;
                    let mut first_partial: Option<String> = None;
                    let mut tick_texts: Vec<serde_json::Value> = Vec::new();
                    let mut ticks_detail: Vec<serde_json::Value> = Vec::new();
                    let mut commit_delay_ms: Vec<u64> = Vec::new();
                    for (slice_ms, words) in &tick_words {
                        let slice_ms = *slice_ms;
                        let end = usize::try_from(slice_ms)
                            .unwrap_or(usize::MAX)
                            .saturating_mul(16);
                        ticks += 1;
                        let stable_limit = slice_ms.saturating_sub(tail as u64);
                        let committed = committer.commit(stable_limit, false, words);
                        commit_delay_ms.extend(
                            committed
                                .iter()
                                .map(|word| slice_ms.saturating_sub(word.end_ms)),
                        );
                        if ticks_detail_on {
                            ticks_detail.push(serde_json::json!({
                                "end_ms": slice_ms,
                                "words_recognised": words.len(),
                                "last_word_gap_ms": words
                                    .last()
                                    .map(|w| slice_ms.saturating_sub(w.end_ms)),
                                "committed_words": committer.len(),
                                "new_words": committed.len(),
                            }));
                        }
                        if !committed.is_empty() && first_commit_ms.is_none() {
                            first_commit_ms = Some(end / 16);
                            first_partial = Some(committer.committed_text());
                        }
                        if texts {
                            tick_texts.push(serde_json::json!({
                                "end_ms": end / 16,
                                "committed": committer.committed_text(),
                            }));
                        }
                    }
                    let committed: Vec<String> = committer
                        .committed()
                        .iter()
                        .map(|c| normalise(&c.text))
                        .collect();
                    let finals: Vec<String> = final_words
                        .iter()
                        .map(|word| normalise(&word.text))
                        .collect();
                    let prefix_ok = committed.len() <= finals.len()
                        && committed.iter().zip(&finals).all(|(a, b)| a == b);
                    let mut sorted = recognise_ms.clone();
                    sorted.sort_by(f64::total_cmp);
                    let row = serde_json::json!({
                        "file": w,
                        "audio_ms": audio_ms,
                        "interval_ms": interval_ms,
                        "stable_tail_ms": tail,
                        "ticks": ticks,
                        "recognise_ms_median": sorted.get(sorted.len() / 2),
                        "recognise_ms_max": sorted.last(),
                        "final_ms": final_ms,
                        "final_words": finals.len(),
                        "committed_words": committed.len(),
                        "prefix_ok": prefix_ok,
                        "first_commit_ms": first_commit_ms,
                        "committed_share": if finals.is_empty() { 0.0 } else { committed.len() as f64 / finals.len() as f64 },
                    });
                    let mut row = row;
                    if let Some(tau) = tau {
                        let contradicted = committed
                            .iter()
                            .enumerate()
                            .filter(|(i, word)| finals.get(*i) != Some(*word))
                            .count();
                        row["min_word_prob"] = serde_json::json!(tau);
                        row["contradicted_words"] = serde_json::json!(contradicted);
                        row["commit_delay_ms"] = serde_json::json!(commit_delay_ms);
                    }
                    if ticks_detail_on {
                        row["ticks_detail"] = serde_json::json!(ticks_detail);
                    }
                    if texts {
                        row["first_partial"] = serde_json::json!(first_partial);
                        row["final_text"] = serde_json::json!(final_tr.text);
                        row["tick_texts"] = serde_json::json!(tick_texts);
                    }
                    if json {
                        println!("{}", serde_json::to_string(&row)?);
                    } else {
                        println!(
                            "{w}\taudio {audio_ms} ms\ttail {tail}\tticks {ticks}\tcommitted {}/{}\tprefix_ok {prefix_ok}\tfirst_commit {:?} ms\trecognise p50 {:.0} ms",
                            committed.len(),
                            finals.len(),
                            first_commit_ms,
                            sorted.get(sorted.len() / 2).copied().unwrap_or(0.0)
                        );
                    }
                }
            }
        }
        "placement" => {
            let rec = Recognizer::load(&bundle, units)?;
            let report = rec.placement_report()?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        "bench" => {
            let clip = flag_value(&rest, "--clip").context("bench needs --clip <wav>")?;
            let warm: usize = flag_value(&rest, "--warm")
                .unwrap_or_else(|| "5".into())
                .parse()
                .context("--warm needs an integer")?;
            if warm > MAX_BENCH_ITERS {
                bail!("--warm {warm} exceeds {MAX_BENCH_ITERS}");
            }
            let pcm = read_wav_16k_mono(Path::new(&clip))?;
            let audio_s = pcm.len() as f64 / 16_000.0;

            let t0 = Instant::now();
            let mut rec = Recognizer::load(&bundle, units)?;
            let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let t = Instant::now();
            let first = rec.transcribe(&pcm)?;
            let cold_ms = t.elapsed().as_secs_f64() * 1000.0;

            let mut warms = Vec::with_capacity(warm);
            for _ in 0..warm {
                let t = Instant::now();
                let _ = rec.transcribe(&pcm)?;
                warms.push(t.elapsed().as_secs_f64() * 1000.0);
            }
            let mut sorted = warms.clone();
            sorted.sort_by(f64::total_cmp);
            let median = sorted.get(sorted.len() / 2).copied().unwrap_or(0.0);
            let rtf_warm = if audio_s > 0.0 {
                median / 1000.0 / audio_s
            } else {
                0.0
            };
            let row = serde_json::json!({
                "clip": clip,
                "clip_s": audio_s,
                "compute_units": units.as_str(),
                "load_ms": load_ms,
                "cold_ms": cold_ms,
                "warm_ms": warms,
                "warm_median_ms": median,
                "warm_min_ms": sorted.first(),
                "warm_max_ms": sorted.last(),
                "warm_n": warms.len(),
                "rtf_warm": rtf_warm,
                "text": first.text,
            });
            println!("{}", serde_json::to_string_pretty(&row)?);
        }
        "warm-gap" => {
            // An idle-vs-warm measurement. Trials alternate: `idle` sleeps `--idle-ms` and then
            // recognises the first `--window-ms` of the clip (a first partial
            // after a quiet room); `armed` sleeps the same, runs the silent
            // warm pass (what the wake fires), waits `--gap-ms` (the wake to
            // first-tick distance) and then recognises the same window.
            let clip = flag_value(&rest, "--clip").context("warm-gap needs --clip <wav>")?;
            let num = |flag: &str, default: &str| -> Result<u64> {
                flag_value(&rest, flag)
                    .unwrap_or_else(|| default.into())
                    .parse::<u64>()
                    .with_context(|| format!("{flag} needs an integer"))
            };
            let n = num("--n", "20")?;
            if n > MAX_BENCH_ITERS as u64 {
                bail!("--n {n} exceeds {MAX_BENCH_ITERS}");
            }
            let idle_ms = num("--idle-ms", "10000")?;
            let gap_ms = num("--gap-ms", "300")?;
            if idle_ms > MAX_SLEEP_MS || gap_ms > MAX_SLEEP_MS {
                bail!("--idle-ms and --gap-ms must be at most {MAX_SLEEP_MS}");
            }
            let window_ms = num("--window-ms", "1000")?;
            let pcm = read_wav_16k_mono(Path::new(&clip))?;
            let window = usize::try_from(window_ms)
                .unwrap_or(usize::MAX)
                .saturating_mul(16)
                .min(pcm.len());
            let mut rec = Recognizer::load(&bundle, units)?;
            let reference = rec.transcribe(&pcm[..window])?.text;
            let _ = rec.transcribe(&pcm[..window])?;
            let (mut idle, mut armed, mut warm_pass) = (Vec::new(), Vec::new(), Vec::new());
            let mut mismatches = 0usize;
            for trial in 0..n.saturating_mul(2) {
                let arm = trial % 2 == 1;
                std::thread::sleep(std::time::Duration::from_millis(idle_ms));
                if arm {
                    let t = Instant::now();
                    rec.warm()?;
                    warm_pass.push(t.elapsed().as_secs_f64() * 1000.0);
                    std::thread::sleep(std::time::Duration::from_millis(gap_ms));
                }
                let t = Instant::now();
                let text = rec.transcribe(&pcm[..window])?.text;
                let ms = t.elapsed().as_secs_f64() * 1000.0;
                if text != reference {
                    mismatches += 1;
                }
                if arm {
                    armed.push(ms);
                } else {
                    idle.push(ms);
                }
            }
            let p = |v: &[f64], q: f64| -> f64 {
                if v.is_empty() {
                    return 0.0;
                }
                let mut s = v.to_vec();
                s.sort_by(f64::total_cmp);
                s.get(((s.len() - 1) as f64 * q).round() as usize)
                    .copied()
                    .unwrap_or(0.0)
            };
            let row = serde_json::json!({
                "clip": clip,
                "compute_units": units.as_str(),
                "fresh_input": std::env::var("VULPINE_COREML_STT_FRESH_INPUT").as_deref() == Ok("1"),
                "n": n,
                "idle_ms": idle_ms,
                "gap_ms": gap_ms,
                "window_ms": window_ms,
                "idle_first_ms": idle,
                "armed_first_ms": armed,
                "warm_pass_ms": warm_pass,
                "idle_p50": p(&idle, 0.5),
                "idle_p90": p(&idle, 0.9),
                "armed_p50": p(&armed, 0.5),
                "armed_p90": p(&armed, 0.9),
                "warm_pass_p50": p(&warm_pass, 0.5),
                "gain_p50_ms": p(&idle, 0.5) - p(&armed, 0.5),
                "text_mismatches": mismatches,
            });
            println!("{}", serde_json::to_string(&row)?);
        }
        "serve" => {
            // Load once, then decode JSON-line window requests
            // on stdin, one reply line per request, in order (crate::serve).
            // Same decode as `transcribe` (gap repair on, the other passes
            // off), so both give the same text.
            use coreml_stt::serve::{ready_line, serve_loop};
            use std::io::Write as _;
            let t0 = Instant::now();
            let rec = Recognizer::load(&bundle, units)?;
            let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let stdout = std::io::stdout();
            let mut out = stdout.lock();
            serde_json::to_writer(&mut out, &ready_line(load_ms))?;
            out.write_all(b"\n")?;
            out.flush()?;
            let mut decoder = ServeDecoder {
                rec,
                opts: TranscribeOptions::default(),
            };
            let stdin = std::io::stdin();
            let summary = serve_loop(stdin.lock(), out, &mut decoder, &mut ServeAudio)?;
            eprintln!(
                "serve: {} requests, {} decoded, {} errors, {}",
                summary.requests,
                summary.decoded,
                summary.errors,
                if summary.quit { "quit" } else { "end of input" }
            );
        }
        "" => bail!("no command\n{USAGE}"),
        other => bail!("unknown command {other:?}\n{USAGE}"),
    }
    Ok(())
}

#[cfg(target_os = "macos")]
const USAGE: &str = "\
vulpine-coreml-stt --bundle <dir> [--compute-units cpu_only|cpu_and_neural_engine|cpu_and_gpu|all] <command>

  transcribe <wav...> [--json] [--no-seam-gap-repair] [--silence-aligned-windows]
             [--zero-token-retry]
                                 transcribe 16 kHz mono wav files. Gap repair is
                                 ON by default (a no-op under one 15 s window):
                                 any inter-token gap over 1.5 s is re-decoded in
                                 a fresh window centred on it and what it finds
                                 is spliced back. --no-seam-gap-repair is the
                                 merge-only baseline. --silence-aligned-windows
                                 (off by default) starts each window at the
                                 quietest frame within 2 s of the hop.
                                 --zero-token-retry (off by default) re-decodes
                                 a window that reads nothing over speech as two
                                 halves.
                                 Counters land in the long_form object of --json.
  partials <wav...> [--interval-ms 500] [--stable-tail-ms 400[,600]]
           [--first-tick-ms N] [--texts] [--ticks] [--min-word-prob 0[,0.7]] [--json]
                                 replay a clip as an open segment: recognise the
                                 audio so far every interval, commit words ending
                                 inside the stable part, judge against the final.
                                 --first-tick-ms places the first tick (default:
                                 one interval); --texts adds each tick's
                                 committed prefix, the first partial and the
                                 final text to the --json row; --ticks adds a
                                 text-free ticks_detail (words recognised, the
                                 last word's gap to the slice edge, committed
                                 and new word counts per tick);
                                 --min-word-prob sweeps the committer's
                                 confidence holdback (a row per tail and tau,
                                 with contradicted_words and commit_delay_ms)
  serve                          load once, then decode JSON-line requests on stdin
                                 {id, wav_path | pcm_f32le_path, sample_rate}; one
                                 reply line each, in order: {id, text, words[{w,t0,t1}],
                                 decode_ms, audio_s} or {id, error{kind,message}};
                                 a {\"op\":\"ready\"} line first, {\"op\":\"quit\"} ends it
  placement                      per-model op placement from MLComputePlan
  bench --clip <wav> [--warm N]  cold + N warm latencies on one clip
  warm-gap --clip <wav> [--n 20] [--idle-ms 10000] [--gap-ms 300] [--window-ms 1000]
                                 first-window latency after an idle stretch,
                                 without and with the silent warm pass the
                                 wake fires; one JSON row";

/// The real decoder behind `serve`.
#[cfg(target_os = "macos")]
struct ServeDecoder {
    rec: coreml_stt::Recognizer,
    opts: coreml_stt::TranscribeOptions,
}

#[cfg(target_os = "macos")]
impl coreml_stt::serve::WindowDecoder for ServeDecoder {
    fn decode(&mut self, pcm16k: &[f32]) -> Result<coreml_stt::Transcript> {
        Ok(self.rec.transcribe_long_form(pcm16k, &self.opts)?.0)
    }
}

/// `serve`'s audio reader: the CLI's WAV rules, or raw f32le.
#[cfg(target_os = "macos")]
struct ServeAudio;

#[cfg(target_os = "macos")]
impl coreml_stt::serve::AudioReader for ServeAudio {
    fn read(
        &mut self,
        source: &coreml_stt::serve::AudioSource,
    ) -> std::result::Result<Vec<f32>, coreml_stt::serve::ServeError> {
        use coreml_stt::serve::{pcm_f32le_samples, AudioSource, ServeError};
        match source {
            AudioSource::Wav(p) => read_wav_16k_mono(p).map_err(|e| {
                let kind = if format!("{e}").contains(" Hz;") {
                    "unsupported_sample_rate"
                } else {
                    "audio_unreadable"
                };
                ServeError::new(kind, format!("{e:#}"))
            }),
            AudioSource::PcmF32le(p) => {
                read_regular_bounded(p, coreml_stt::serve::MAX_PCM_F32LE_BYTES)
                    .map_err(|e| {
                        ServeError::new("audio_unreadable", format!("{}: {e}", p.display()))
                    })
                    .and_then(|b| pcm_f32le_samples(&b))
            }
        }
    }
}

/// Case-folded, punctuation-stripped word for prefix comparison.
#[cfg(target_os = "macos")]
fn normalise(word: &str) -> String {
    word.chars()
        .filter(|c| c.is_alphanumeric() || *c == '\'')
        .collect::<String>()
        .to_lowercase()
}

#[cfg(target_os = "macos")]
fn flag_value(args: &[String], flag: &str) -> Option<String> {
    args.iter()
        .position(|a| a == flag)
        .and_then(|i| args.get(i + 1).cloned())
}

#[cfg(target_os = "macos")]
const MAX_WAV_BYTES: usize = 256 * 1024 * 1024;
#[cfg(target_os = "macos")]
const MAX_WAV_SAMPLES: usize = 64 * 1024 * 1024;
#[cfg(target_os = "macos")]
const MAX_BENCH_ITERS: usize = 10_000;
#[cfg(target_os = "macos")]
const MAX_SLEEP_MS: u64 = 3_600_000;

#[cfg(target_os = "macos")]
fn open_regular_file(path: &Path, max_bytes: usize) -> Result<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    // Refuses symlinks, FIFOs, and fd leaks atomically.
    const FLAGS: i32 = libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC;
    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(FLAGS)
        .open(path)
        .with_context(|| format!("opening {}", path.display()))?;
    let meta = file
        .metadata()
        .with_context(|| format!("stat {}", path.display()))?;
    if !meta.file_type().is_file() {
        bail!("{} is not a regular file", path.display());
    }
    if meta.len() > max_bytes as u64 {
        bail!("{} exceeds {max_bytes}-byte limit", path.display());
    }
    Ok(file)
}

#[cfg(target_os = "macos")]
fn read_regular_bounded(path: &Path, max_bytes: usize) -> Result<Vec<u8>> {
    use std::io::Read as _;
    let file = open_regular_file(path, max_bytes)?;
    let mut buf = Vec::new();
    file.take(max_bytes.saturating_add(1) as u64)
        .read_to_end(&mut buf)?;
    if buf.len() > max_bytes {
        bail!("{} exceeds {max_bytes}-byte limit", path.display());
    }
    Ok(buf)
}

/// Read a mono 16 kHz WAV into `[-1, 1]` floats. Refuses anything else rather
/// than silently resampling: a wrong sample rate would shift every mel frame.
#[cfg(target_os = "macos")]
fn read_wav_16k_mono(path: &Path) -> Result<Vec<f32>> {
    use std::io::Read as _;
    let file = open_regular_file(path, MAX_WAV_BYTES)?;
    let mut reader = hound::WavReader::new(std::io::BufReader::new(
        file.take(MAX_WAV_BYTES.saturating_add(1) as u64),
    ))
    .with_context(|| format!("opening {}", path.display()))?;
    let spec = reader.spec();
    if spec.sample_rate != 16_000 {
        bail!(
            "{} is {} Hz; this crate needs 16 kHz",
            path.display(),
            spec.sample_rate
        );
    }
    if spec.channels != 1 {
        bail!(
            "{} has {} channels; this crate needs mono",
            path.display(),
            spec.channels
        );
    }
    if (reader.len() as usize) > MAX_WAV_SAMPLES {
        bail!("{} exceeds {MAX_WAV_SAMPLES}-sample limit", path.display());
    }
    let pcm: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => {
            let mut out = Vec::new();
            for sample in reader.samples::<f32>() {
                let v = sample?;
                if !v.is_finite() {
                    bail!("{} contains non-finite f32 sample", path.display());
                }
                if out.len() >= MAX_WAV_SAMPLES {
                    bail!("{} exceeds {MAX_WAV_SAMPLES}-sample limit", path.display());
                }
                out.push(v);
            }
            out
        }
        hound::SampleFormat::Int => {
            if !(1..=32).contains(&spec.bits_per_sample) {
                bail!(
                    "{} has unsupported bits_per_sample {}",
                    path.display(),
                    spec.bits_per_sample
                );
            }
            let scale = 1.0 / (1i64 << (spec.bits_per_sample - 1)) as f32;
            let mut out = Vec::new();
            for sample in reader.samples::<i32>() {
                let v = sample?;
                if out.len() >= MAX_WAV_SAMPLES {
                    bail!("{} exceeds {MAX_WAV_SAMPLES}-sample limit", path.display());
                }
                out.push(v as f32 * scale);
            }
            out
        }
    };
    Ok(pcm)
}
