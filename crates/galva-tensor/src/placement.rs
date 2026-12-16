//! Device placement — where tensors are created. ADR 0017's discipline, at
//! the one point where placement is a policy rather than a mechanics:
//! operations derive device from their operands, so the only question a
//! language-level `--device` flag has to answer is where *creation* lands.
//!
//! The design is a thread-local selection because the engine is single-threaded
//! by construction (the same reason the autodiff tape can be). `None` means
//! the host — the default today, per SPEC §9: during the CUDA transition the
//! CPU is the default device, and `auto`'s policy flips measured, not guessed.

use std::cell::RefCell;
use std::rc::Rc;

use galva_cuda::CudaDevice;

thread_local! {
    static CREATION_DEVICE: RefCell<Option<Rc<CudaDevice>>> = const { RefCell::new(None) };
    /// Whether the environment fallback has been consulted — once per thread,
    /// never again: environment is process configuration, not a control flow.
    static ENV_CONSULTED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The environment fallback: `GALVA_DEVICE=cuda` selects device placement in
/// any process that never calls `select_cuda` — compiled binaries above all,
/// which have no `--device` flag of their own yet. Named after the CUDA
/// ecosystem's own convention (`CUDA_VISIBLE_DEVICES`): placement is process
/// configuration. An explicit `select_cuda` call always wins because it runs
/// before the first tensor exists, and the fallback only ever fires once at
/// the first creation. Unknown values are ignored rather than fatal — a typo
/// in the environment must not crash a program that never asked about it,
/// though silence here is defensible only because the default (CPU) is the
/// documented behavior when nothing is selected.
fn consult_environment() {
    ENV_CONSULTED.with(|c| c.set(true));
    if std::env::var("GALVA_DEVICE").as_deref() == Ok("cuda")
        && let Ok(device) = CudaDevice::open(0)
    {
        CREATION_DEVICE.with(|d| *d.borrow_mut() = Some(Rc::new(device)));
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
