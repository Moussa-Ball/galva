//! Operation census — counts and output-element totals per op kind.
//!
//! Active only when `GALVA_TENSOR_CENSUS=1`; otherwise `tick` is a no-op
//! branch on a cached boolean. Counts are exact (no timing distortion), so
//! they can be trusted as fusion design input. The report prints at process
//! exit. Shared by the interpreter and compiled programs, since both run the
//! same kernels.

use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};

#[derive(Default)]
struct Stat {
    count: u64,
    out_elems: u64,
    nanos: u64,
}

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("GALVA_TENSOR_CENSUS").is_ok())
}

fn registry() -> &'static Mutex<BTreeMap<&'static str, Stat>> {
    static REG: OnceLock<Mutex<BTreeMap<&'static str, Stat>>> = OnceLock::new();
    REG.get_or_init(|| {
        // Print the report at process exit, whatever the main program is.
        // `atexit` without a libc dependency — the symbol is always linked on
        // the supported platforms. SAFETY: `dump` is a plain function with no
        // captures, valid for the whole process lifetime; atexit is sound to
        // call once here during lazy initialization.
        unsafe extern "C" fn dump() {
            dump_report();
        }
        unsafe {
            atexit(dump);
        }
        Mutex::new(BTreeMap::new())
    })
}

unsafe extern "C" {
    fn atexit(f: unsafe extern "C" fn()) -> i32;
}

pub(crate) fn tick(name: &'static str, out_elems: usize) {
    if !enabled() {
        return;
    }
    if let Ok(mut reg) = registry().lock() {
        let stat = reg.entry(name).or_default();
        stat.count += 1;
        stat.out_elems += out_elems as u64;
    }
}

/// Record one operation with its wall time. The clock read costs tens of
/// nanoseconds itself, so treat the numbers comparatively, not absolutely.
pub(crate) fn tick_timed(name: &'static str, out_elems: usize, nanos: u64) {
    if !enabled() {
        return;
    }
    if let Ok(mut reg) = registry().lock() {
        let stat = reg.entry(name).or_default();
        stat.count += 1;
        stat.out_elems += out_elems as u64;
        stat.nanos += nanos;
    }
}

/// A scope guard timing an operation into the census — zero cost when the
/// census is off beyond one branch and one clock read.
pub(crate) struct TimedOp {
    name: &'static str,
    elems: usize,
    start: Option<std::time::Instant>,
}

pub(crate) fn time_op(name: &'static str, elems: usize) -> TimedOp {
    // Leaf ops inside a backward pass record under a suffixed name, so the
    // report separates forward work from backward work exactly — without it
    // `t_backward_all` (which contains its nested ops) cannot be disjointed.
    let name = if crate::in_backward() {
        match name {
            "t_arrange" => "b_arrange",
            "t_contract" => "b_contract",
            "t_unary" => "b_unary",
            "t_reduce" => "b_reduce",
            "t_softmax" => "b_softmax",
            "t_add" => "b_add",
            "t_mul" => "b_mul",
            "t_div" => "b_div",
            "t_sub" => "b_sub",
            other => other,
        }
    } else {
        name
    };
    TimedOp {
        name,
        elems,
        // No clock read at all when the census is off — measurement
        // infrastructure must never distort what it measures.
        start: enabled().then(std::time::Instant::now),
    }
}

impl Drop for TimedOp {
    fn drop(&mut self) {
        if let Some(start) = self.start {
            tick_timed(self.name, self.elems, start.elapsed().as_nanos() as u64);
        }
    }
}

fn dump_report() {
    let Ok(reg) = registry().lock() else { return };
    if reg.is_empty() {
        return;
    }
    eprintln!("\n== tensor census (count / output elements) ==");
    let mut rows: Vec<_> = reg.iter().collect();
    rows.sort_by_key(|(_, s)| std::cmp::Reverse(s.out_elems));
    let total_elems: u64 = rows.iter().map(|(_, s)| s.out_elems).sum();
    let total_count: u64 = rows.iter().map(|(_, s)| s.count).sum();
    let total_nanos: u64 = rows.iter().map(|(_, s)| s.nanos).sum();
    for (name, s) in rows {
        eprintln!(
            "{name:<14} {:>9} ops  {:>12} elems  ({:.1}%)  {:>8.1}% time",
            s.count,
            s.out_elems,
            s.out_elems as f64 / total_elems.max(1) as f64 * 100.0,
            s.nanos as f64 / total_nanos.max(1) as f64 * 100.0
        );
    }
    eprintln!("total          {total_count:>9} ops  {total_elems:>12} elems");
}
