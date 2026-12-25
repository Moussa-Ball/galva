//! Device placement — where tensors are created. ADR 0017's discipline, at
//! the one point where placement is a policy rather than a mechanics:
//! operations derive device from their operands, so the only question a
//! language-level `--device` flag has to answer is where *creation* lands.
//!
//! The design is a thread-local selection because the engine is single-threaded
//! by construction (the same reason the autodiff tape can be). `auto` is the
//! default per SPEC §9, and its policy is the measured one: the best available
//! GPU when one opens, the CPU otherwise — CUDA beats the CPU oracle on every
//! measurement of record, toy sizes included, and the gap widens with scale.
//! The probe is lazy (first creation, never startup), silent on failure (a
//! machine without a working GPU simply runs on CPU, which is the correct
//! answer there), and explicit selection always wins.

use std::cell::RefCell;
use std::rc::Rc;

use galva_cuda::CudaDevice;

thread_local! {
    static CREATION_DEVICE: RefCell<Option<Rc<CudaDevice>>> = const { RefCell::new(None) };
    /// `--device cpu` said out loud — without this, "no CUDA selected" and
    /// "CPU pinned explicitly" would be indistinguishable, and `auto` would
    /// override a choice the user made in words.
    static EXPLICIT_CPU: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Whether the environment fallback has been consulted — once per thread,
    /// never again: environment is process configuration, not a control flow.
    static ENV_CONSULTED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Placement resolution, once per thread at the first creation. Order of
/// precedence, exactly as SPEC §9 promises: an explicit selection always
/// wins (the interpreter calls `select_cuda`/`select_cpu` before the first
/// tensor exists); then the environment — `GALVA_DEVICE` is process
/// configuration in the `CUDA_VISIBLE_DEVICES` tradition, `cuda` and `cpu`
/// both honored, unknown values ignored rather than fatal (a typo must not
/// crash a program that never asked about it); then `auto`, the measured
/// default — probe device 0, keep it when it opens, fall back to the host
/// silently when it does not. Silent because the fallback is the correct
/// answer on a machine without a working GPU, not a degradation to warn
/// about: same language, same semantics, the honest numerics of SPEC §9.
fn consult_environment() {
    ENV_CONSULTED.with(|c| c.set(true));
    // An explicit selection already made wins over everything — nothing
    // to resolve.
    if CREATION_DEVICE.with(|d| d.borrow().is_some()) || EXPLICIT_CPU.with(|c| c.get()) {
        return;
    }
    match std::env::var("GALVA_DEVICE").as_deref() {
        Ok("cuda") => {
            if let Ok(device) = CudaDevice::open(0) {
                CREATION_DEVICE.with(|d| *d.borrow_mut() = Some(Rc::new(device)));
            }
        }
        Ok("cpu") => {}
        _ => {
            // auto — the measured default.
            if let Ok(device) = CudaDevice::open(0) {
                CREATION_DEVICE.with(|d| *d.borrow_mut() = Some(Rc::new(device)));
            }
        }
    }
}

/// Where creation lands for the rest of this thread's lifetime — called once
/// by the interpreter or runtime entry point, never mid-program. Opening the
/// device happens here, so a machine without CUDA fails the flag in plain
/// words at startup rather than at the first tensor.
pub fn select_cuda(ordinal: usize) -> Result<(), crate::TensorError> {
    let device = CudaDevice::open(ordinal).map_err(|e| {
        crate::TensorError(format!(
            "--device cuda was requested but the device refuses to open — {}",
            e.message
        ))
    })?;
    CREATION_DEVICE.with(|d| *d.borrow_mut() = Some(Rc::new(device)));
    Ok(())
}

/// Pin creation to the host explicitly — `--device cpu` in words. Wins over
/// the environment and over `auto`, exactly as an explicit selection must.
pub fn select_cpu() {
    EXPLICIT_CPU.with(|c| c.set(true));
    CREATION_DEVICE.with(|d| *d.borrow_mut() = None);
}

/// The selected creation device, if any — `None` means host placement.
pub(crate) fn creation_device() -> Option<Rc<CudaDevice>> {
    let consulted = ENV_CONSULTED.with(|c| c.get());
    if !consulted {
        consult_environment();
    }
    CREATION_DEVICE.with(|d| d.borrow().clone())
}

/// True when creation currently lands on a CUDA device.
pub fn cuda_selected() -> bool {
    CREATION_DEVICE.with(|d| d.borrow().is_some())
}
