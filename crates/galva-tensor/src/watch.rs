//! Watch — the M7 learning-debugger instrumentation inside the engine (ADR 0018).
//!
//! The design in one paragraph: when watch is on, every tensor the engine
//! produces is checked for non-finite values where it is born — fused into
//! the arithmetic write loops where the hot paths are, scanned after the fact
//! where it is not, never re-read on the happy path. Provenance rides
//! thread-locals the interpreter sets around evaluation — the layer being
//! run, the step counted by backward passes — so a report names the step,
//! the operation, the layer and the source line in plain words. Everything
//! is a no-op branch when watch is off, and the fused counters do not even
//! exist in the binary: the SPEC's `off` level costs nothing.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use crate::TensorError;

/// Where in the user's program a tensor was born — file, line, column.
/// A plain-data type because galva-tensor is a leaf crate: the interpreter
/// converts its spans, the engine never interprets them.
#[derive(Clone, Debug)]
pub struct Site {
    pub file: Rc<str>,
    pub line: u32,
    pub col: u32,
}

/// What the scan found in one tensor.
#[derive(Clone, Copy, Debug, Default)]
pub struct ScanStats {
    pub len: usize,
    pub nan: usize,
    pub pos_inf: usize,
    pub neg_inf: usize,
    pub zeros: usize,
    pub min: f32,
    pub max: f32,
}

impl ScanStats {
    pub fn finite(&self) -> bool {
        self.nan == 0 && self.pos_inf == 0 && self.neg_inf == 0
    }
    pub fn non_finite(&self) -> usize {
        self.nan + self.pos_inf + self.neg_inf
    }
}

/// The scan over one contiguous f32 slice — the numbers every sentinel is
/// built from, in a single memory pass.
pub fn scan_slice(data: &[f32]) -> ScanStats {
    let mut stats = ScanStats {
        len: data.len(),
        min: f32::INFINITY,
        max: f32::NEG_INFINITY,
        ..Default::default()
    };
    for &v in data {
        if v.is_nan() {
            stats.nan += 1;
        } else if v == f32::INFINITY {
            stats.pos_inf += 1;
        } else if v == f32::NEG_INFINITY {
            stats.neg_inf += 1;
        } else {
            if v == 0.0 {
                stats.zeros += 1;
            }
            if v < stats.min {
                stats.min = v;
            }
            if v > stats.max {
                stats.max = v;
            }
        }
    }
    if data.is_empty() {
        stats.min = 0.0;
        stats.max = 0.0;
    }
    stats
}

/// The detection scan — the hot path of watch. Statistics cost half the pass
/// and the sentinels that need them are slice 6, so the watch scan detects:
/// NaN and ±Inf counts, nothing else. Classification for the error report
/// re-reads the data with scan_slice — once per run, where cost is invisible.
pub fn scan_detect(data: &[f32]) -> ScanStats {
    let mut stats = ScanStats {
        len: data.len(),
        ..Default::default()
    };
    for &v in data {
        if v.is_nan() {
            stats.nan += 1;
        } else if v == f32::INFINITY {
            stats.pos_inf += 1;
        } else if v == f32::NEG_INFINITY {
            stats.neg_inf += 1;
        }
    }
    stats
}

thread_local! {
    static ENABLED: Cell<bool> = const { Cell::new(false) };
    static CURRENT_SITE: RefCell<Option<Site>> = const { RefCell::new(None) };
    static LAYER_STACK: RefCell<Vec<Rc<str>>> = const { RefCell::new(Vec::new()) };
    static STEP: Cell<u64> = const { Cell::new(0) };
    /// Some while a backward pass is running — the scan then reports against
    /// the backward context rather than the forward expression.
    static IN_BACKWARD: Cell<bool> = const { Cell::new(false) };
}

pub fn enable() {
    ENABLED.with(|e| e.set(true));
}

pub fn disable() {
    ENABLED.with(|e| e.set(false));
}

pub fn enabled() -> bool {
    ENABLED.with(|e| e.get())
}

/// The interpreter sets the site of the expression it is evaluating. One
/// thread-local write per expression — nothing against tree-walking cost,
/// and the uniform rule covers operators, methods and builtins alike.
pub fn set_site(file: Rc<str>, line: u32, col: u32) {
    if !enabled() {
        return;
    }
    CURRENT_SITE.with(|s| *s.borrow_mut() = Some(Site { file, line, col }));
}

pub fn current_site() -> Option<Site> {
    if !enabled() {
        return None;
    }
    CURRENT_SITE.with(|s| s.borrow().clone())
}

pub fn enter_layer(name: Rc<str>) {
    if enabled() {
        LAYER_STACK.with(|l| l.borrow_mut().push(name));
    }
}

pub fn exit_layer() {
    if enabled() {
        LAYER_STACK.with(|l| {
            l.borrow_mut().pop();
        });
    }
}

pub fn current_layer() -> Option<Rc<str>> {
    if !enabled() {
        return None;
    }
    LAYER_STACK.with(|l| l.borrow().last().cloned())
}

pub fn step() -> u64 {
    STEP.with(|s| s.get())
}

/// A backward pass begins: the step it belongs to is the current one, and
/// the scan now reports against the backward context. The counter increments
/// when the pass ends, so forward+backward of iteration N are both step N.
pub fn backward_begin() {
    if enabled() {
        IN_BACKWARD.with(|b| b.set(true));
    }
}

pub fn backward_end() {
    if enabled() {
        IN_BACKWARD.with(|b| b.set(false));
        STEP.with(|s| s.set(s.get() + 1));
    }
}

pub fn in_backward_watch() -> bool {
    enabled() && IN_BACKWARD.with(|b| b.get())
}

/// Describe what the scan found, for the sentinel report — plain words,
/// numbers included, no jargon.
fn describe(stats: &ScanStats) -> String {
    let mut parts = Vec::new();
    if stats.nan > 0 {
        parts.push(format!("{} NaN", stats.nan));
    }
    if stats.pos_inf > 0 {
        parts.push(format!("{} +Inf", stats.pos_inf));
    }
    if stats.neg_inf > 0 {
        parts.push(format!("{} -Inf", stats.neg_inf));
    }
    format!("{} out of {} values", parts.join(", "), stats.len)
}

/// The production funnel calls here for every tensor the engine makes while
/// watch is on. Finite is the silent, zero-report happy path; the first
/// non-finite value becomes the sentinel error — one root cause in plain
/// words, never the cascade downstream.
pub(crate) fn scan_produced(stats: ScanStats, op_name: &str) -> Result<(), TensorError> {
    if stats.finite() {
        return Ok(());
    }
    let phase = if in_backward_watch() {
        "backward"
    } else {
        "forward"
    };
    let layer = current_layer()
        .map(|l| format!(" in layer `{l}`"))
        .unwrap_or_default();
    // Under watch every tensor is scanned at birth, so anything that reached
    // an operation as an input was finite — the operation created the
    // non-finite values itself. That sentence is the point of the debugger.
    // Constructors have no inputs: in forward they are data entering the
    // program; in backward they are the fused per-element arithmetic of a
    // backward rule (slice 3 names the rule — the mechanism rides the tape).
    let created = if op_name == "constructor" {
        if in_backward_watch() {
            "created inside the fused arithmetic of a backward rule".to_string()
        } else {
            "the numbers entering the program were already non-finite — check the data itself"
                .to_string()
        }
    } else {
        "its inputs were finite, this operation created them".to_string()
    };
    let producer = if op_name == "constructor" {
        "a tensor constructor".to_string()
    } else {
        format!("`{op_name}`")
    };
    Err(TensorError(format!(
        "watch: first non-finite values in {phase} — step {}, produced by {producer}{layer}: {} — {created}",
        step(),
        describe(&stats),
    )))
}
