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

/// Where in the user's program a tensor was born — file and byte offsets of
/// the expression. A plain-data type because galva-tensor is a leaf crate:
/// the interpreter hands its spans over unchanged and the engine never
/// interprets them — they come back verbatim when a deferred report needs
/// its frame (ADR 0018 slice 5).
#[derive(Clone, Debug)]
pub struct Site {
    pub file: Rc<str>,
    pub start: usize,
    pub end: usize,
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

thread_local! {
    /// Replay mode (ADR 0018 slice 8): everything watch does, plus the
    /// autopsy — when the fault is found, the producing operation's inputs
    /// are measured and dumped. `galva debug` is this mode, and nothing else:
    /// deterministic re-execution means the same fault fires at the same
    /// step, so the replay needs no capture machinery at all.
    static REPLAY: Cell<bool> = const { Cell::new(false) };
    /// The program's entry file — the replay hint names it verbatim.
    static PROGRAM_FILE: RefCell<Option<String>> = const { RefCell::new(None) };
}

pub fn enable_replay() {
    REPLAY.with(|r| r.set(true));
}

pub fn replay() -> bool {
    REPLAY.with(|r| r.get())
}

pub fn set_program_file(path: &str) {
    PROGRAM_FILE.with(|f| *f.borrow_mut() = Some(path.to_string()));
}

/// The exact words every sentinel report ends with (ADR 0018 §5) — the
/// command is the replay: re-execution is deterministic, the same fault
/// fires at the same step. Pointless inside the replay itself.
pub fn replay_hint() -> String {
    if replay() {
        return String::new();
    }
    match PROGRAM_FILE.with(|f| f.borrow().clone()) {
        Some(file) => format!("\nreplay this step: galva debug {file}"),
        None => String::new(),
    }
}

/// The interpreter sets the site of the expression it is evaluating. One
/// thread-local write per expression — nothing against tree-walking cost,
/// and the uniform rule covers operators, methods and builtins alike.
pub fn set_site(file: Rc<str>, start: usize, end: usize) {
    if !enabled() {
        return;
    }
    CURRENT_SITE.with(|s| *s.borrow_mut() = Some(Site { file, start, end }));
}

/// The end of the program is a scan drain point: a forward-only run that
/// never copies a tensor back still gets its detection before exiting.
/// Errs with the deferred fault's report, exactly like a synchronous scan.
pub fn end_of_program() -> crate::Result<()> {
    if !enabled() {
        return Ok(());
    }
    crate::cuda_scan::end_of_program()
}

/// The recorded provenance of a deferred GPU fault — the interpreter reads
/// this when the error surfaces, so the rendered span is the producing
/// expression's, not whatever happens to be evaluating at the drain.
pub fn take_fault_site() -> Option<(Site, u64, bool)> {
    crate::cuda_scan::take_fault()
}

/// Reset the deferred scan state — called when a program ends, however it
/// ends, so the next program in the process starts clean.
pub fn reset_scan() {
    crate::cuda_scan::reset();
    // Every piece of per-program sentinel state belongs to one run, never
    // to the next in the process: consecutive counts per site, and the
    // running medians gradient spikes are judged against.
    DEAD_RELU_STATE.with(|s| s.borrow_mut().clear());
    ROUTER_STATE.with(|s| s.borrow_mut().clear());
    NORM_HISTORY.with(|h| h.borrow_mut().clear());
}

pub fn current_site() -> Option<Site> {
    if !enabled() {
        return None;
    }
    CURRENT_SITE.with(|s| s.borrow().clone())
}

/// The raw current site for the interpreter's stack discipline — unlike
/// `current_site`, available whether or not watch is on, so the restore is
/// always the exact inverse of the save.
pub fn site_now() -> Option<Site> {
    CURRENT_SITE.with(|s| s.borrow().clone())
}

/// Restore a site saved with `site_now` — the parent expression's, after a
/// subexpression returns. No-op cost: one thread-local write.
pub fn restore_site(site: Option<Site>) {
    if !enabled() {
        return;
    }
    CURRENT_SITE.with(|s| *s.borrow_mut() = site);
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
                    "watch: exploding gradient — step {step}, `{name}` ({} elements): norm {norm:.3e}, {ratio:.0}× its running median {median:.3e}. The run continues — a spike is evidence, not certainty; if values go non-finite, watch stops there.{}",
                    count,
                    replay_hint()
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

/// The shared wording of the non-finite report — one message shape whether
/// detection is synchronous (CPU) or deferred to the step boundary (CUDA).
fn report_body(
    stats: &ScanStats,
    op_name: &str,
    phase: &str,
    step: u64,
    layer: Option<&str>,
    in_backward: bool,
) -> String {
    let layer = layer
        .map(|l| format!(" in layer `{l}`"))
        .unwrap_or_default();
    // Under watch every tensor is scanned at birth, so anything that reached
    // an operation as an input was finite — the operation created the
    // non-finite values itself. That sentence is the point of the debugger.
    // Constructors have no inputs: in forward they are data entering the
    // program; in backward they are the fused per-element arithmetic of a
    // backward rule (slice 3 names the rule — the mechanism rides the tape).
    let created = if op_name == "constructor" {
        if in_backward {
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
    format!(
        "watch: first non-finite values in {phase} — step {step}, produced by {producer}{layer}: {} — {created}",
        describe(stats),
    )
}

/// The autopsy of the fault's inputs — replay's evidence (ADR 0018 slice
/// 8). One line per input: what produced it, its shape, and what it was made
/// of, measured once at the fault. CUDA inputs are copied back for this —
/// the copy is the point of replay mode, never of watch: the replay trades
/// performance for information, and the documents say so.
pub fn autopsy(inputs: &[Rc<crate::Tensor>]) -> String {
    let mut out = String::from("\ninputs at the fault:");
    for (i, input) in inputs.iter().enumerate() {
        let producer = match &input.node {
            Some(node) => format!("produced by `{}`", node.op.name()),
            None => "a leaf — data or a parameter".to_string(),
        };
        let shape = input
            .axes
            .iter()
            .map(|a| format!("{}={}", a.name, a.size))
            .collect::<Vec<_>>()
            .join(", ");
        let data: Vec<f32> = match &input.storage {
            crate::Storage::Cpu(values) => values.clone(),
            crate::Storage::Cuda(buf) => buf
                .copy_to_host()
                .map(|bytes| {
                    bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| f32::from_le_bytes(*c))
                        .collect()
                })
                .unwrap_or_default(),
        };
        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;
        let mut sum = 0f64;
        let mut finite = 0usize;
        let mut non_finite = 0usize;
        for v in &data {
            if v.is_finite() {
                finite += 1;
                sum += *v as f64;
                if *v < min {
                    min = *v;
                }
                if *v > max {
                    max = *v;
                }
            } else {
                non_finite += 1;
            }
        }
        let body = if finite == 0 {
            format!(
                "no finite values at all — {non_finite} non-finite out of {}",
                data.len()
            )
        } else {
            let mean = sum / finite as f64;
            let finite_word = if non_finite == 0 {
                "all finite".to_string()
            } else {
                format!("{non_finite} non-finite inside")
            };
            format!("{finite_word}, min {min}, max {max}, mean {mean:.4}")
        };
        out.push_str(&format!("\n  input {i} — {producer} [{shape}]: {body}"));
    }
    out
}

/// The production funnel calls here for every tensor the engine makes while
/// watch is on. Finite is the silent, zero-report happy path; the first
/// non-finite value becomes the sentinel error — one root cause in plain
/// words, never the cascade downstream. In replay mode the report grows the
/// inputs' autopsy — the evidence the replay exists for.
pub(crate) fn scan_produced(
    stats: ScanStats,
    op_name: &str,
    inputs: &[Rc<crate::Tensor>],
) -> Result<(), TensorError> {
    if stats.finite() {
        return Ok(());
    }
    let in_backward = in_backward_watch();
    let phase = if in_backward { "backward" } else { "forward" };
    let layer = current_layer();
    let mut body = report_body(
        &stats,
        op_name,
        phase,
        step(),
        layer.as_deref(),
        in_backward,
    );
    if replay() {
        body.push_str(&autopsy(inputs));
    }
    body.push_str(&replay_hint());
    Err(TensorError(body))
}

/// The CUDA drain's report — the same words built from recorded provenance,
/// because detection there fires at the step boundary, in a context that no
/// longer remembers the producing operation (ADR 0018 slice 5: deferred in
/// time, never in identity).
pub(crate) fn deferred_report(
    stats: &ScanStats,
    op_name: &str,
    step: u64,
    layer: Option<&str>,
    in_backward: bool,
) -> String {
    let phase = if in_backward { "backward" } else { "forward" };
    report_body(stats, op_name, phase, step, layer, in_backward)
}

// ---------------------------------------------------------------------------
// Statistical sentinels (ADR 0018 §7) — dead units, router collapse
//
// Both are warnings, never stops: a statistic is evidence, not certainty,
// exactly like the exploding-gradient sentinel. State is a per-site count of
// consecutive condemning observations — the site is the persistent identity,
// because tensors are reborn every step but the line that produces them is
// not. Each report discloses its own threshold when it fires.
// ---------------------------------------------------------------------------

/// Consecutive all-zero steps before the dead-relu sentinel fires. A healthy
/// relu output is exactly all-zero only by accident, never ten steps in a
/// row: once every pre-activation stays negative, the gradient there is
/// exactly zero and the units cannot recover — that is the fault.
pub const DEAD_RELU_THRESHOLD: u64 = 10;

/// Mean row sum-of-squares at which a softmax counts as collapsed: rows of a
/// softmax sum to one, so the row sum-of-squares runs from 1/E (uniform over
/// E choices) to 1 (one-hot). 0.99 means every row is essentially one-hot —
/// in a router, one expert takes everything and the others never train.
pub const ROUTER_COLLAPSE_SUMSQ: f64 = 0.99;

/// Consecutive saturated steps before the router-collapse sentinel fires.
pub const ROUTER_COLLAPSE_THRESHOLD: u64 = 10;

/// Where a sentinel stands for one source site: consecutive condemning
/// observations, and whether the report already fired — a sentinel speaks
/// once per site, not every step forever.
type SentinelState = std::collections::HashMap<(String, usize, usize), (u64, bool)>;

thread_local! {
    static DEAD_RELU_STATE: RefCell<SentinelState> = RefCell::new(SentinelState::new());
    static ROUTER_STATE: RefCell<SentinelState> = RefCell::new(SentinelState::new());
}

fn site_key(site: &Site) -> (String, usize, usize) {
    (site.file.to_string(), site.start, site.end)
}

/// file:line for a warning line — computed from the source at fire time,
/// which is rare, so reading the file costs nothing that matters.
fn site_line(site: &Site) -> String {
    let line = std::fs::read_to_string(site.file.as_ref())
        .ok()
        .map(|source| {
            source
                .bytes()
                .take(site.start)
                .filter(|b| *b == b'\n')
                .count()
                + 1
        });
    match line {
        Some(line) => format!("{}:{}", site.file, line),
        None => format!("{}:{}", site.file, site.start),
    }
}

/// One relu output observed at the step boundary: `all_zero` is exact — not
/// almost, exactly — because exact zero is what makes the gradient vanish.
pub fn observe_dead_relu(site: &Site, layer: Option<Rc<str>>, all_zero: bool) {
    if !enabled() {
        return;
    }
    let key = site_key(site);
    let fire = DEAD_RELU_STATE.with(|state| {
        let mut state = state.borrow_mut();
        let entry = state.entry(key).or_insert((0, false));
        if all_zero {
            entry.0 += 1;
        } else {
            entry.0 = 0;
        }
        entry.0 >= DEAD_RELU_THRESHOLD && !entry.1 && {
            entry.1 = true;
            true
        }
    });
    if fire {
        let step = step();
        let layer = layer
            .map(|l| format!(", in layer `{l}`"))
            .unwrap_or_default();
        eprintln!(
            "watch: dead relu — step {step}{layer}, at {}: the output has been exactly all-zero for {DEAD_RELU_THRESHOLD} consecutive steps — these units cannot fire again, their gradient is exactly zero forever. Statistical sentinel: evidence, not certainty; the threshold is {DEAD_RELU_THRESHOLD} consecutive steps.{}",
            site_line(site),
            replay_hint()
        );
    }
}

/// One softmax output observed at the step boundary, reduced to its mean row
/// sum-of-squares — the concentration measure that needs no row structure:
/// rows sum to one, so the mean of row sum-of-squares is the tensor sum of
/// squares scaled by the row length over the element count.
pub fn observe_router(site: &Site, layer: Option<Rc<str>>, mean_row_sumsq: f64) {
    if !enabled() {
        return;
    }
    let saturated = mean_row_sumsq >= ROUTER_COLLAPSE_SUMSQ;
    let key = site_key(site);
    let fire = ROUTER_STATE.with(|state| {
        let mut state = state.borrow_mut();
        let entry = state.entry(key).or_insert((0, false));
        if saturated {
            entry.0 += 1;
        } else {
            entry.0 = 0;
        }
        entry.0 >= ROUTER_COLLAPSE_THRESHOLD && !entry.1 && {
            entry.1 = true;
            true
        }
    });
    if fire {
        let step = step();
        let layer = layer
            .map(|l| format!(", in layer `{l}`"))
            .unwrap_or_default();
        eprintln!(
            "watch: router collapse — step {step}{layer}, at {}: the softmax has been saturated near one-hot for {ROUTER_COLLAPSE_THRESHOLD} consecutive steps (mean row sum-of-squares {mean_row_sumsq:.3} against the {ROUTER_COLLAPSE_SUMSQ} threshold) — in a router, one expert takes everything and the others never train. Statistical sentinel: evidence, not certainty; the threshold is {ROUTER_COLLAPSE_THRESHOLD} consecutive steps.{}",
            site_line(site),
            replay_hint()
        );
    }
}
