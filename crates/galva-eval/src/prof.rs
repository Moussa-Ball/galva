//! Coarse profiler for the M5 measurement (ADR 0002): how much of the
//! interpreter's time is real tensor work versus everything else.
//! Active only when GALVA_PROFILE=1; otherwise the timer is a no-op
//! beyond one relaxed atomic load per operation.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

static TENSOR_NANOS: AtomicU64 = AtomicU64::new(0);
static BACKWARD_NANOS: AtomicU64 = AtomicU64::new(0);

pub struct Timer {
    start: Instant,
    counter: &'static AtomicU64,
    active: bool,
}

impl Timer {
    pub fn tensor() -> Self {
        Self::start(&TENSOR_NANOS)
    }
    pub fn backward() -> Self {
        Self::start(&BACKWARD_NANOS)
    }
    fn start(counter: &'static AtomicU64) -> Self {
        Timer {
            start: Instant::now(),
            counter,
            active: enabled(),
        }
    }
}

impl Drop for Timer {
    fn drop(&mut self) {
        if self.active {
            self.counter
                .fetch_add(self.start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }
}

fn enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("GALVA_PROFILE").is_ok())
}

/// Print the accumulated shares — called once when a program finishes.
pub fn report(total_nanos: u64) {
    if !enabled() {
        return;
    }
    let tensor = TENSOR_NANOS.load(Ordering::Relaxed);
    let backward = BACKWARD_NANOS.load(Ordering::Relaxed);
    let pct = |x: u64| (x as f64) / (total_nanos.max(1) as f64) * 100.0;
    eprintln!(
        "profile: tensor ops {:.1}%  backward {:.1}%  everything else {:.1}%",
        pct(tensor),
        pct(backward),
        100.0 - pct(tensor) - pct(backward)
    );
}
