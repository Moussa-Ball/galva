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
// The interpreter names tensors as it binds them (ADR 0018 slice 4):
// gradient health is reported against the names the user wrote, never
// against engine internals. Keyed by tensor id; entries for dead ids are
// harmless because a backward pass only looks up ids in its own graph —
// growth is bounded by a simple reset far beyond real debugging runs.
thread_local! {
    static NAMES: RefCell<std::collections::HashMap<u64, String>> =
        RefCell::new(std::collections::HashMap::new());
    /// Per-name norm history — a small ring, enough for a running median.
    static NORM_HISTORY: RefCell<std::collections::HashMap<String, Vec<f64>>> =
        RefCell::new(std::collections::HashMap::new());
    /// A name reports its spike once per run — the first time is the
    /// diagnosis, the repetitions are noise.
    static REPORTED: RefCell<std::collections::HashMap<String, u64>> =
        RefCell::new(std::collections::HashMap::new());
}

/// Register the name a tensor was just bound to. Called from the
/// interpreter's assign/declare funnels; a no-op when watch is off.
pub fn name_tensor(id: u64, name: &str) {
    if !enabled() {
        return;
    }
    NAMES.with(|n| {
        let mut n = n.borrow_mut();
        // Bounded memory: past one hundred thousand names the registry
        // resets — far beyond a debugging run, and re-populated naturally
        // as the program keeps assigning.
        if n.len() > 100_000 {
            n.clear();
        }
        n.insert(id, name.to_string());
    });
}

/// The gradient-health check at the end of a backward pass (slice 4).
/// `leaves` is (tensor id, squared norm, element count) for every graph
/// tensor that carries a gradient this step — the norms arrive pre-squared
/// because the engine measured them where the data lives.
///
/// The sentinel fires when a norm is beyond BOTH an absolute floor and a
/// large multiple of its own running median — a healthy large norm is not
/// a fault, a spike is. The thresholds are here in the open, not hidden in
/// the report: floor 1e4, ratio 100, after 4 steps of baseline. It prints
/// and the run continues: a spike is statistical evidence, not certainty —
/// unlike a NaN, which is certain.
pub fn check_gradient_norms(named: &[(String, f64, usize)]) {
    if !enabled() {
        return;
    }
    const FLOOR: f64 = 1e4;
    const RATIO: f64 = 100.0;
    const WARMUP: usize = 4;
    let step = step();
    for (name, sq_norm, count) in named {
        let norm = sq_norm.sqrt();
        let verdict = NORM_HISTORY.with(|h| {
            let mut h = h.borrow_mut();
            let history = h.entry(name.clone()).or_default();
            let verdict = if history.len() >= WARMUP && norm > FLOOR {
                let mut sorted = history.clone();
                sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let median = sorted[sorted.len() / 2];
                if median > 0.0 && norm > RATIO * median {
                    Some((median, norm / median))
                } else {
                    None
                }
            } else {
                None
            };
            history.push(norm);
            if history.len() > 16 {
                history.remove(0);
            }
            verdict
        });
        if let Some((median, ratio)) = verdict {
            let already = REPORTED.with(|r| r.borrow().contains_key(name));
            if !already {
                REPORTED.with(|r| {
                    r.borrow_mut().insert(name.clone(), step);
                });
                eprintln!(
                    "watch: exploding gradient — step {step}, `{name}` ({} elements): norm {norm:.3e}, {ratio:.0}× its running median {median:.3e}. The run continues — a spike is evidence, not certainty; if values go non-finite, watch stops there.",
                    count
                );
            }
        }
    }
}

/// The name a tensor was bound to, if the interpreter registered one.
pub fn lookup_name(id: u64) -> Option<String> {
    if !enabled() {
        return None;
    }
    NAMES.with(|n| n.borrow().get(&id).cloned())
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
