//! The decoder's span nests under whatever span its caller runs in and stays inside a budget. The TDT loop is backend-agnostic, so a scripted joint stands in for
//! CoreML; no model loads.

use std::time::Duration;

use anyhow::Result;
use fastrace::collector::SpanContext;
use fastrace::Span;
use vulpine_spans::testing::{assert_nests, assert_within, capture, one};

use crate::decode::{tdt_greedy, TdtConfig, TdtSteps};

const BLANK: u32 = 8192;

/// Emits token 5 on every even frame and a blank on every odd one, each advancing one frame.
struct EveryFrame(usize);

impl TdtSteps for EveryFrame {
    fn n_frames(&self) -> usize {
        self.0
    }
    fn reset(&mut self) -> Result<()> {
        Ok(())
    }
    fn predict(&mut self, _token: u32) -> Result<()> {
        Ok(())
    }
    fn joint(&mut self, t: usize) -> Result<(u32, u32, f32)> {
        Ok(if t.is_multiple_of(2) {
            (5, 1, 0.9)
        } else {
            (BLANK, 1, 1.0)
        })
    }
}

#[test]
fn spans_tdt_decode_nests_under_its_turn_span_inside_a_budget() {
    let spans = capture();
    let turn = Span::root("turn", vulpine_spans::root_context());
    let context = SpanContext::from_span(&turn).expect("the capture samples every root");
    let emits = {
        let _guard = turn.set_local_parent();
        tdt_greedy(&mut EveryFrame(188), &TdtConfig::default()).unwrap()
    };
    assert_eq!(emits.len(), 94);
    drop(turn);

    let trace = spans.trace(context.trace_id);
    let decode = assert_nests(&trace, "turn", "coreml_stt.tdt_decode");
    // 188 scripted joint steps take microseconds; 50 ms is the "something is wrong" line, far under a real window.
    assert_within(decode, Duration::from_millis(50));
    let property = |key: &str| {
        decode
            .properties
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.to_string())
    };
    assert_eq!(property("frames").as_deref(), Some("188"));
    assert_eq!(property("tokens").as_deref(), Some("94"));
}

#[test]
fn spans_tdt_decode_outside_any_span_records_nothing() {
    let spans = capture();
    let before = spans.trace(fastrace::collector::TraceId(0)).len();
    tdt_greedy(&mut EveryFrame(4), &TdtConfig::default()).unwrap();
    // No local parent: a LocalSpan has nothing to attach to, so no trace (and no trace id 0) gains a span.
    assert_eq!(spans.trace(fastrace::collector::TraceId(0)).len(), before);
    let turn = Span::root("turn", vulpine_spans::root_context());
    let context = SpanContext::from_span(&turn).unwrap();
    drop(turn);
    let trace = spans.trace(context.trace_id);
    assert_eq!(one(&trace, "turn").name, "turn");
    assert_eq!(trace.len(), 1, "the decode above did not join this trace");
}
