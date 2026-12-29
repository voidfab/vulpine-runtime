// Copyright (c) The Vulpine authors. Licensed under MIT OR Apache-2.0 (see the
// workspace `license` field).
//
// Token-and-Duration Transducer (TDT) greedy decode.
//
// Written from NVIDIA/NeMo's published description of the TDT
// greedy decoding rule for `parakeet-tdt-*` (a transducer whose joint network
// emits, per step, a token distribution and a *duration* distribution over a
// small set of frame advances) and from the exported model's own `model.mil`
// signature. No third-party implementation was consulted for the loop; the
// later parity fixtures (the `parity` test module) were checked
// against NeMo-parity ports read statically, and moved the symbol-budget rule
// onto NeMo's.
//
// The loop is deliberately backend-agnostic (`TdtSteps`) so it can be unit
// tested against a synthetic joint with no CoreML model present.

use anyhow::Result;

/// One emitted token and the encoder frames it spans.
#[derive(Debug, Clone, PartialEq)]
pub struct Emit {
    /// Vocabulary id (never the blank id).
    pub token: u32,
    /// Encoder frame index the token was emitted at.
    pub frame: usize,
    /// Frame index the emission advances to (`frame + duration`).
    pub end_frame: usize,
    /// Softmax probability the joint assigned to the token.
    pub prob: f32,
}

/// Decoding rule parameters.
#[derive(Debug, Clone, Copy)]
pub struct TdtConfig {
    /// Blank index inside the joint's *token* logits.
    ///
    /// For parakeet-tdt-0.6b-v3 this is 8192: the joint emits 8198 logits =
    /// 8193 token logits + 5 duration logits, and the vocabulary file holds
    /// 8192 real entries (ids 0..=8191), so the one remaining token slot,
    /// 8192, is the blank. There is no explicit `<blk>` entry in the vocab.
    pub blank_id: u32,
    /// Upper bound on joint steps (emissions and blanks, NeMo's
    /// `max_symbols`) before the frame must advance. Without it a duration-0
    /// loop that keeps predicting a token never advances.
    pub max_symbols_per_frame: usize,
}

impl Default for TdtConfig {
    fn default() -> Self {
        Self {
            blank_id: 8192,
            max_symbols_per_frame: 10,
        }
    }
}

/// Optional token logits or sparse top-K `(token_id, logit)` candidates from a joint step.
#[derive(Debug, Clone, Copy, Default)]
pub enum JointCandidates<'a> {
    #[default]
    None,
    Dense(&'a [f32]),
    SparseTopK(&'a [(u32, f32)]),
}

/// Summary of phrase-boost activity across a single TDT decode pass (no transcript text).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TdtBoostStats {
    pub boosted_frames: usize,
    pub net_score: f32,
}

/// Decode-time phrase booster hook applied inside [`tdt_greedy_with_boost`].
pub trait TdtPhraseBooster: Send {
    fn reset(&mut self);
    fn boost_step(
        &mut self,
        raw_token: u32,
        raw_prob: f32,
        candidates: JointCandidates<'_>,
    ) -> Result<Option<(u32, f32)>>;
    fn on_emit(&mut self, token: u32) -> Result<()>;
    fn finish(&mut self) -> Result<TdtBoostStats>;
}

/// What the greedy loop needs from a transducer.
///
/// `predict` advances the prediction (decoder) network; `joint` scores the
/// current prediction state against encoder frame `t` and returns the
/// argmax token, the argmax duration, and the token probability.
pub trait TdtSteps {
    /// Number of valid encoder frames.
    fn n_frames(&self) -> usize;

    /// Reset the prediction network to its start-of-sequence state.
    fn reset(&mut self) -> Result<()>;

    /// Feed `token` to the prediction network, replacing its output state.
    fn predict(&mut self, token: u32) -> Result<()>;

    /// Score encoder frame `t` against the current prediction output.
    /// Returns `(token_id, duration, token_prob)`.
    fn joint(&mut self, t: usize) -> Result<(u32, u32, f32)>;

    /// Optional token logits or sparse top-K `(token_id, logit)` candidates from the most recent
    /// `joint(t)` call, used when decode-time phrase boosting is enabled.
    fn joint_candidates(&self) -> JointCandidates<'_> {
        JointCandidates::None
    }
}

/// Greedy TDT decode.
///
/// At frame `t` the joint is evaluated once. If the argmax token is blank the
/// loop advances by `max(duration, 1)` frames (the `max` keeps a
/// blank-with-duration-0 from stalling). Otherwise the token is emitted, fed
/// to the prediction network, and the loop advances by `duration` — which may
/// legitimately be 0, meaning "emit another symbol at this same frame".
///
/// `max_symbols_per_frame` bounds the joint steps (blanks included) taken
/// before the frame must move; when a step spends it, the loop advances one
/// frame beyond that step's duration, as NeMo's `GreedyTDTInfer` does. The
/// test module's `parity` fixtures pin this against the reference.
///
/// The loop runs inside a `coreml_stt.tdt_decode` span (properties `frames`, `tokens`) nested under the
/// caller's local span; with no local parent, or with fastrace's `enable` off, it records nothing.
pub fn tdt_greedy<B: TdtSteps + ?Sized>(backend: &mut B, cfg: &TdtConfig) -> Result<Vec<Emit>> {
    let (emits, _) = tdt_greedy_with_boost(backend, cfg, None)?;
    Ok(emits)
}

/// Greedy TDT decode with an optional decode-time [`TdtPhraseBooster`].
/// When `booster` is `None`, behavior is identical to [`tdt_greedy`].
pub fn tdt_greedy_with_boost<'a, B: TdtSteps + ?Sized>(
    backend: &mut B,
    cfg: &TdtConfig,
    mut booster: Option<&mut (dyn TdtPhraseBooster + 'a)>,
) -> Result<(Vec<Emit>, TdtBoostStats)> {
    let n = backend.n_frames();
    let _span = fastrace::local::LocalSpan::enter_with_local_parent("coreml_stt.tdt_decode")
        .with_property(|| ("frames", n.to_string()));
    let mut out: Vec<Emit> = Vec::new();
    backend.reset()?;
    if let Some(b) = booster.as_deref_mut() {
        b.reset();
    }

    let mut t: usize = 0;
    // Joint steps taken in the current outer step, blanks included (NeMo's
    // `symbols_added`).
    let mut steps: usize = 0;
    while t < n {
        let (mut token, duration, mut prob) = backend.joint(t)?;
        if let Some(b) = booster.as_deref_mut() {
            let candidates = backend.joint_candidates();
            if let Some((boosted_token, boosted_prob)) = b.boost_step(token, prob, candidates)? {
                token = boosted_token;
                prob = boosted_prob;
            }
        }
        steps = steps.saturating_add(1);
        let skip = duration as usize;

        if token == cfg.blank_id {
            if skip == 0 {
                // NeMo re-scores this same (frame, prediction state) until the
                // budget runs out and then advances one frame. The joint is
                // pure, so every retry is this blank again: take the one-frame
                // advance now and skip the wasted joint calls.
                t = t.saturating_add(1);
                steps = 0;
                continue;
            }
        } else {
            out.push(Emit {
                token,
                frame: t,
                end_frame: t.saturating_add(skip),
                prob,
            });
            if let Some(b) = booster.as_deref_mut() {
                b.on_emit(token)?;
            }
            backend.predict(token)?;
        }

        t = t.saturating_add(skip);
        if steps >= cfg.max_symbols_per_frame {
            // Budget spent: NeMo advances one frame MORE, on top of the last
            // step's duration, even when that duration was positive.
            t = t.saturating_add(1);
            steps = 0;
        } else if skip > 0 {
            steps = 0;
        }
    }
    let stats = match booster {
        Some(b) => b.finish()?,
        None => TdtBoostStats::default(),
    };
    fastrace::local::LocalSpan::add_property(|| ("tokens", out.len().to_string()));
    if stats.boosted_frames > 0 {
        fastrace::local::LocalSpan::add_property(|| {
            ("boosted_frames", stats.boosted_frames.to_string())
        });
    }
    Ok((out, stats))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A scripted joint: a queue of `(token, duration, prob)` triples handed
    /// out in order, recording which frame each call saw.
    struct Scripted {
        n: usize,
        script: Vec<(u32, u32, f32)>,
        calls: Vec<usize>,
        fed: Vec<u32>,
        resets: usize,
        i: usize,
    }

    impl Scripted {
        fn new(n: usize, script: Vec<(u32, u32, f32)>) -> Self {
            Self {
                n,
                script,
                calls: Vec::new(),
                fed: Vec::new(),
                resets: 0,
                i: 0,
            }
        }
    }

    impl TdtSteps for Scripted {
        fn n_frames(&self) -> usize {
            self.n
        }
        fn reset(&mut self) -> Result<()> {
            self.resets += 1;
            Ok(())
        }
        fn predict(&mut self, token: u32) -> Result<()> {
            self.fed.push(token);
            Ok(())
        }
        fn joint(&mut self, t: usize) -> Result<(u32, u32, f32)> {
            self.calls.push(t);
            let v = *self.script.get(self.i).unwrap_or(&(8192, 4, 1.0));
            self.i += 1;
            Ok(v)
        }
    }

    const BLANK: u32 = 8192;

    #[test]
    fn blank_with_duration_advances_by_duration() {
        let mut b = Scripted::new(8, vec![(BLANK, 2, 1.0), (BLANK, 3, 1.0), (BLANK, 4, 1.0)]);
        let out = tdt_greedy(&mut b, &TdtConfig::default()).unwrap();
        assert!(out.is_empty());
        assert_eq!(b.calls, vec![0, 2, 5]);
        assert_eq!(b.resets, 1);
    }

    #[test]
    fn blank_with_duration_zero_still_advances_one_frame() {
        // The `max(duration, 1)` guard: without it this is an infinite loop.
        let mut b = Scripted::new(3, vec![(BLANK, 0, 1.0), (BLANK, 0, 1.0), (BLANK, 0, 1.0)]);
        let out = tdt_greedy(&mut b, &TdtConfig::default()).unwrap();
        assert!(out.is_empty());
        assert_eq!(b.calls, vec![0, 1, 2]);
    }

    #[test]
    fn token_is_emitted_fed_back_and_advances_by_duration() {
        let mut b = Scripted::new(8, vec![(7, 2, 0.9), (11, 3, 0.8), (BLANK, 4, 1.0)]);
        let out = tdt_greedy(&mut b, &TdtConfig::default()).unwrap();
        assert_eq!(
            out,
            vec![
                Emit {
                    token: 7,
                    frame: 0,
                    end_frame: 2,
                    prob: 0.9
                },
                Emit {
                    token: 11,
                    frame: 2,
                    end_frame: 5,
                    prob: 0.8
                },
            ]
        );
        // Every emitted token is fed back to the prediction network, in order.
        assert_eq!(b.fed, vec![7, 11]);
        assert_eq!(b.calls, vec![0, 2, 5]);
    }

    #[test]
    fn duration_zero_emits_and_stays_on_the_frame() {
        let mut b = Scripted::new(
            4,
            vec![(3, 0, 1.0), (4, 0, 1.0), (5, 1, 1.0), (BLANK, 4, 1.0)],
        );
        let out = tdt_greedy(&mut b, &TdtConfig::default()).unwrap();
        let frames: Vec<usize> = out.iter().map(|e| e.frame).collect();
        let toks: Vec<u32> = out.iter().map(|e| e.token).collect();
        assert_eq!(toks, vec![3, 4, 5]);
        // Three symbols, two of them at frame 0; the third advances to 1.
        assert_eq!(frames, vec![0, 0, 0]);
        assert_eq!(b.calls, vec![0, 0, 0, 1]);
        // A duration-0 emission spans no frames.
        assert_eq!(out[0].end_frame, 0);
    }

    #[test]
    fn symbol_bound_forces_progress_on_a_duration_zero_loop() {
        // A joint stuck emitting token 3 with duration 0 forever.
        let script = vec![(3u32, 0u32, 1.0f32); 64];
        let mut b = Scripted::new(2, script);
        let cfg = TdtConfig {
            blank_id: BLANK,
            max_symbols_per_frame: 10,
        };
        let out = tdt_greedy(&mut b, &cfg).unwrap();
        // Exactly the budget per frame, for each of the two frames.
        assert_eq!(out.len(), 20);
        assert_eq!(out.iter().filter(|e| e.frame == 0).count(), 10);
        assert_eq!(out.iter().filter(|e| e.frame == 1).count(), 10);
    }

    #[test]
    fn symbol_counter_resets_after_a_nonzero_duration() {
        // 8 zero-duration emissions then a duration-1 (nine steps, one under
        // the budget): the count must not carry over into the next frame.
        // Ten steps would spend the budget and take NeMo's extra frame; see
        // the `parity` module.
        let mut script: Vec<(u32, u32, f32)> = vec![(3, 0, 1.0); 8];
        script.push((4, 1, 1.0));
        script.extend(vec![(5u32, 0u32, 1.0f32); 3]);
        script.push((6, 1, 1.0));
        let mut b = Scripted::new(2, script);
        let out = tdt_greedy(&mut b, &TdtConfig::default()).unwrap();
        assert_eq!(out.len(), 13);
        assert_eq!(out.iter().filter(|e| e.frame == 0).count(), 9);
        assert_eq!(out.iter().filter(|e| e.frame == 1).count(), 4);
    }

    #[test]
    fn decode_stops_at_the_frame_count() {
        let mut b = Scripted::new(0, vec![(3, 1, 1.0)]);
        let out = tdt_greedy(&mut b, &TdtConfig::default()).unwrap();
        assert!(out.is_empty());
        assert!(b.calls.is_empty());
    }

    #[test]
    fn a_wrong_blank_id_corrupts_the_decode() {
        // Guard rail for the trap the v3 bundle sets: the vocab has 8192
        // entries and no `<blk>`, so `len - 1` (8191) is a *real* token.
        // With that fallback every true blank is emitted as text and the
        // real 8191 is silently swallowed.
        let script = vec![(BLANK, 2, 1.0), (8191, 2, 1.0), (BLANK, 2, 1.0)];
        let good = tdt_greedy(
            &mut Scripted::new(6, script.clone()),
            &TdtConfig {
                blank_id: 8192,
                max_symbols_per_frame: 10,
            },
        )
        .unwrap();
        // The two blanks are silence; the one real token, 8191, is the text.
        assert_eq!(good.iter().map(|e| e.token).collect::<Vec<_>>(), vec![8191]);

        let bad = tdt_greedy(
            &mut Scripted::new(6, script),
            &TdtConfig {
                blank_id: 8191,
                max_symbols_per_frame: 10,
            },
        )
        .unwrap();
        // With `len - 1` as the blank the silence becomes text and the real
        // token disappears: id 8192 is not even in the vocabulary, so
        // detokenisation would then fail or emit garbage.
        assert_eq!(
            bad.iter().map(|e| e.token).collect::<Vec<_>>(),
            vec![8192, 8192]
        );
        assert_ne!(good, bad);
    }

    /// Parity fixtures: hand-built joint logits, no model,
    /// pinned against NVIDIA NeMo's `GreedyTDTInfer._greedy_decode`
    /// (`rnnt_greedy_decoding.py`), the TDT greedy rule parakeet-tdt is
    /// scored with. NeMo's loop was read through three ports: parakeet.cpp
    /// `src/tdt.cpp` (`tdt_greedy`, a line-for-line port whose own
    /// `tests/test_tdt_greedy.cpp` holds it to token-id parity with NeMo at
    /// `max_symbols = 10`), CrispASR `src/parakeet.cpp` and
    /// parakeet-coreml-swift `GreedyTDTDecoder.swift`. The NeMo loop:
    ///
    /// ```text
    /// while t < T:
    ///     symbols_added = 0; need_loop = True
    ///     while need_loop and symbols_added < max_symbols:
    ///         k = argmax(logits[:V+1]); skip = durations[argmax(logits[V+1:])]
    ///         if k != blank: emit k at t; advance the prediction net
    ///         symbols_added += 1; t += skip; need_loop = skip == 0
    ///     if skip == 0: skip = 1          # dead store in NeMo: t is not moved
    ///     if symbols_added == max_symbols: t += 1
    /// ```
    ///
    /// What is pinned, and why:
    ///
    /// * Joint layout: `V + 1 + D` logits, `V` = 8192 vocabulary pieces, the
    ///   blank at index `V`, then `D` = 5 duration logits for durations
    ///   `[0, 1, 2, 3, 4]`. Token and duration are two separate argmaxes; the
    ///   token probability is a softmax over the token slice only (NeMo's
    ///   `max_prob` confidence excludes the duration logits). The exported
    ///   `joint-decision` graph does this split on device; these fixtures
    ///   pin the rule the host loop is written against.
    /// * Blank never emits and never touches the prediction network.
    /// * Budget: `max_symbols` = 10 joint steps per outer step, blanks
    ///   included. When the budget is spent the frame advances by one MORE,
    ///   on top of the last step's duration, including a positive one.
    ///   CrispASR and parakeet-coreml-swift advance by the duration alone and
    ///   do not count a blank toward the budget; this loop follows NeMo and
    ///   parakeet.cpp. It only bites on a frame that
    ///   already emitted nine duration-0 symbols, so real output moves
    ///   rarely if ever.
    /// * Blank with duration 0: NeMo re-scores the SAME (frame, prediction
    ///   state) until the budget runs out, then takes the `+1`. The joint is
    ///   a pure function, so every retry answers the same blank; this loop takes
    ///   the `+1` at once. Same transcript, up to nine fewer joint calls: a
    ///   documented, observationally equivalent divergence.
    mod parity {
        use super::super::*;

        const V: usize = 8192;
        const BLANK: u32 = V as u32;
        const DURATIONS: [u32; 5] = [0, 1, 2, 3, 4];

        /// One joint output row: `token` wins the token slice and duration
        /// index `d` wins the duration slice.
        fn row(token: u32, d: usize) -> Vec<f32> {
            let mut l = vec![0f32; V + 1 + DURATIONS.len()];
            l[token as usize] = 8.0;
            l[V + 1 + d] = 4.0;
            l
        }

        /// A joint that replays hand-built logits and reads them the way
        /// NeMo does: two argmaxes over the split row, a softmax over the
        /// token slice for the confidence.
        struct Logits {
            n: usize,
            rows: Vec<Vec<f32>>,
            i: usize,
            calls: Vec<usize>,
            fed: Vec<u32>,
        }

        impl Logits {
            fn new(n: usize, rows: Vec<Vec<f32>>) -> Self {
                Self {
                    n,
                    rows,
                    i: 0,
                    calls: Vec::new(),
                    fed: Vec::new(),
                }
            }
        }

        fn argmax(xs: &[f32]) -> usize {
            let mut best = 0;
            for (i, &x) in xs.iter().enumerate() {
                if x > xs[best] {
                    best = i;
                }
            }
            best
        }

        impl TdtSteps for Logits {
            fn n_frames(&self) -> usize {
                self.n
            }
            fn reset(&mut self) -> Result<()> {
                Ok(())
            }
            fn predict(&mut self, token: u32) -> Result<()> {
                self.fed.push(token);
                Ok(())
            }
            fn joint(&mut self, t: usize) -> Result<(u32, u32, f32)> {
                self.calls.push(t);
                let l = self
                    .rows
                    .get(self.i)
                    .cloned()
                    .unwrap_or_else(|| row(BLANK, 4));
                self.i += 1;
                let (tok, dur) = l.split_at(V + 1);
                let k = argmax(tok);
                let d = DURATIONS[argmax(dur)];
                let m = tok[k];
                let z: f32 = tok.iter().map(|x| (x - m).exp()).sum();
                Ok((k as u32, d, 1.0 / z))
            }
        }

        fn run(n: usize, rows: Vec<Vec<f32>>) -> (Vec<Emit>, Logits) {
            let mut b = Logits::new(n, rows);
            let out = tdt_greedy(&mut b, &TdtConfig::default()).unwrap();
            (out, b)
        }

        #[test]
        fn token_and_duration_are_separate_argmaxes_over_the_split_row() {
            // A duration logit larger than every token logit must not leak
            // into the token argmax, and the confidence is a softmax over
            // the token slice alone.
            let mut l = vec![0f32; V + 1 + DURATIONS.len()];
            l[42] = 2.0;
            l[V + 1 + 3] = 50.0;
            let (out, b) = run(8, vec![l]);
            assert_eq!(out[0].token, 42);
            assert_eq!(out[0].end_frame, 3);
            let want = 2f32.exp() / (2f32.exp() + V as f32);
            assert!((out[0].prob - want).abs() < 1e-6, "{}", out[0].prob);
            assert_eq!(b.calls[..2], [0, 3]);
        }

        #[test]
        fn the_blank_is_the_last_token_slot_and_never_reaches_the_predictor() {
            let (out, b) = run(6, vec![row(BLANK, 2), row(8191, 1), row(BLANK, 4)]);
            assert_eq!(out.iter().map(|e| e.token).collect::<Vec<_>>(), [8191]);
            assert_eq!(b.fed, [8191]);
            assert_eq!(b.calls, [0, 2, 3]);
        }

        #[test]
        fn budget_spent_on_a_positive_duration_emit_takes_nemos_extra_frame() {
            // Nine duration-0 emissions, then a tenth with duration 2: NeMo
            // lands on 0 + 2 + 1 = 3, not 2.
            let mut rows: Vec<Vec<f32>> = (0..9).map(|_| row(3, 0)).collect();
            rows.push(row(4, 2));
            let (out, b) = run(8, rows);
            assert_eq!(out.len(), 10);
            assert!(out.iter().all(|e| e.frame == 0));
            assert_eq!(out[9].end_frame, 2, "the token's own span is its duration");
            assert_eq!(b.calls[10], 3);
        }

        #[test]
        fn budget_spent_on_a_positive_duration_blank_takes_nemos_extra_frame() {
            // The blank is the tenth joint step: it counts toward the budget.
            let mut rows: Vec<Vec<f32>> = (0..9).map(|_| row(3, 0)).collect();
            rows.push(row(BLANK, 2));
            let (out, b) = run(8, rows);
            assert_eq!(out.len(), 9);
            assert_eq!(b.calls[10], 3);
        }

        #[test]
        fn one_step_under_the_budget_advances_by_the_duration_alone() {
            let mut rows: Vec<Vec<f32>> = (0..8).map(|_| row(3, 0)).collect();
            rows.push(row(4, 2));
            let (_, b) = run(8, rows);
            assert_eq!(b.calls[9], 2);
        }

        #[test]
        fn budget_spent_on_duration_zero_advances_exactly_one_frame() {
            let rows: Vec<Vec<f32>> = (0..10).map(|_| row(3, 0)).collect();
            let (out, b) = run(8, rows);
            assert_eq!(out.len(), 10);
            assert_eq!(b.calls[10], 1);
        }

        #[test]
        fn blank_duration_zero_after_emissions_lands_where_nemos_spin_lands() {
            // NeMo would re-score (frame 0, same state) until the budget ran
            // out and then take +1; the pure joint answers blank every time,
            // so the next scored frame is 1 either way.
            let rows = vec![row(3, 0), row(4, 0), row(BLANK, 0), row(5, 1)];
            let (out, b) = run(4, rows);
            assert_eq!(out.iter().map(|e| e.token).collect::<Vec<_>>(), [3, 4, 5]);
            assert_eq!(b.calls[..4], [0, 0, 0, 1]);
        }

        #[test]
        fn a_step_that_overshoots_the_last_frame_ends_the_decode() {
            let (out, b) = run(3, vec![row(7, 4), row(9, 1)]);
            assert_eq!(out.len(), 1);
            assert_eq!(out[0].end_frame, 4);
            assert_eq!(b.calls, [0]);
        }
    }

    type SparseStep = (u32, u32, f32, Vec<(u32, f32)>);

    struct SparseBackend {
        n: usize,
        steps: Vec<SparseStep>,
        idx: usize,
        last_candidates: Vec<(u32, f32)>,
        fed: Vec<u32>,
    }

    impl TdtSteps for SparseBackend {
        fn n_frames(&self) -> usize {
            self.n
        }
        fn reset(&mut self) -> Result<()> {
            self.idx = 0;
            self.last_candidates.clear();
            Ok(())
        }
        fn predict(&mut self, token: u32) -> Result<()> {
            self.fed.push(token);
            Ok(())
        }
        fn joint(&mut self, _t: usize) -> Result<(u32, u32, f32)> {
            let (tok, dur, prob, cands) = self
                .steps
                .get(self.idx)
                .cloned()
                .unwrap_or_else(|| (BLANK, 1, 1.0, vec![(BLANK, 5.0)]));
            self.idx += 1;
            self.last_candidates = cands;
            Ok((tok, dur, prob))
        }
        fn joint_candidates(&self) -> JointCandidates<'_> {
            JointCandidates::SparseTopK(&self.last_candidates)
        }
    }

    struct FlipToToken {
        target: u32,
        boosted_frames: usize,
        emitted: Vec<u32>,
    }

    impl TdtPhraseBooster for FlipToToken {
        fn reset(&mut self) {
            self.boosted_frames = 0;
            self.emitted.clear();
        }
        fn boost_step(
            &mut self,
            _raw_token: u32,
            _raw_prob: f32,
            candidates: JointCandidates<'_>,
        ) -> Result<Option<(u32, f32)>> {
            if let JointCandidates::SparseTopK(cands) = candidates {
                if cands.iter().any(|&(id, _)| id == self.target) {
                    self.boosted_frames += 1;
                    return Ok(Some((self.target, 0.92)));
                }
            }
            Ok(None)
        }
        fn on_emit(&mut self, token: u32) -> Result<()> {
            self.emitted.push(token);
            Ok(())
        }
        fn finish(&mut self) -> Result<TdtBoostStats> {
            Ok(TdtBoostStats {
                boosted_frames: self.boosted_frames,
                net_score: (self.boosted_frames as f32) * 2.0,
            })
        }
    }

    #[test]
    fn tdt_greedy_with_boost_applies_sparse_candidates_and_feeds_predictor() {
        let mut backend = SparseBackend {
            n: 2,
            steps: vec![
                (10, 1, 0.6, vec![(10, 4.5), (42, 4.1)]),
                (BLANK, 1, 0.9, vec![(BLANK, 6.0)]),
            ],
            idx: 0,
            last_candidates: Vec::new(),
            fed: Vec::new(),
        };
        let mut booster = FlipToToken {
            target: 42,
            boosted_frames: 0,
            emitted: Vec::new(),
        };
        let (emits, stats) =
            tdt_greedy_with_boost(&mut backend, &TdtConfig::default(), Some(&mut booster)).unwrap();
        assert_eq!(emits.len(), 1);
        assert_eq!(emits[0].token, 42);
        assert_eq!(backend.fed, vec![42]);
        assert_eq!(booster.emitted, vec![42]);
        assert_eq!(
            stats,
            TdtBoostStats {
                boosted_frames: 1,
                net_score: 2.0,
            }
        );

        let unboosted = tdt_greedy(&mut backend, &TdtConfig::default()).unwrap();
        assert_eq!(unboosted.len(), 1);
        assert_eq!(unboosted[0].token, 10);
    }
}
