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
//! Resolution is lazy: the environment is read at the first tensor creation,
//! never at startup, so tensor-free programs never pay for a broken machine
//! they do not use. Explicit selection always wins over the environment.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use galva_cuda::CudaDevice;

thread_local! {
    static CREATION_DEVICE: RefCell<Option<Rc<CudaDevice>>> = const { RefCell::new(None) };
    /// `--device cpu` said out loud — without this, "no CUDA selected" and
    /// "CPU pinned explicitly" would be indistinguishable, and `auto` would
    /// override a choice the user made in words.
    static EXPLICIT_CPU: Cell<bool> = const { Cell::new(false) };
    /// `--device auto` said out loud. Auto is also the default, but saying it
    /// must override a broken or pinned `GALVA_DEVICE` rather than read it.
    static EXPLICIT_AUTO: Cell<bool> = const { Cell::new(false) };
    /// Whether the environment fallback has been consulted — once per thread,
    /// never again: environment is process configuration, not control flow.
    static ENV_CONSULTED: Cell<bool> = const { Cell::new(false) };
    /// A bad explicit environment choice repeats forever. Caching the error is
    /// what keeps the second creation from becoming a silent CPU fallback.
    static ENV_ERROR: RefCell<Option<crate::TensorError>> = const { RefCell::new(None) };
    /// The auto probe itself runs at most once per thread. Its failure is the
    /// correct silent CPU answer of SPEC §9; its success is cached in
    /// CREATION_DEVICE like every other selected device.
    static AUTO_PROBED: Cell<bool> = const { Cell::new(false) };
}

fn probe_auto() -> Option<Rc<CudaDevice>> {
    if let Some(device) = CREATION_DEVICE.with(|d| d.borrow().clone()) {
        return Some(device);
    }
    if AUTO_PROBED.with(|p| p.get()) {
        return None;
    }
    AUTO_PROBED.with(|p| p.set(true));
    if let Ok(device) = CudaDevice::open(0) {
        let device = Rc::new(device);
        CREATION_DEVICE.with(|d| *d.borrow_mut() = Some(device.clone()));
        return Some(device);
    }
    None
}

/// Read and resolve `GALVA_DEVICE`, once per thread. Accepted values are
/// `auto`, `cpu` and `cuda`; unset and empty both mean `auto`. An explicit
/// `cuda` that cannot open is a repeatable typed error naming both the
/// environment variable and the driver's reason. `auto`'s fallback to CPU is
/// silent because it is the correct answer on a machine without a working
/// GPU, not a degradation of a choice the user made.
fn consult_environment() {
    ENV_CONSULTED.with(|c| c.set(true));
    let value = std::env::var_os("GALVA_DEVICE")
        .map(|v| v.to_string_lossy().into_owned())
        .unwrap_or_default();
    match value.as_str() {
        "" | "auto" => {
            let _ = probe_auto();
        }
        "cpu" => {}
        "cuda" => match CudaDevice::open(0) {
            Ok(device) => CREATION_DEVICE.with(|d| *d.borrow_mut() = Some(Rc::new(device))),
            Err(e) => ENV_ERROR.with(|slot| {
                *slot.borrow_mut() = Some(crate::TensorError(format!(
                    "GALVA_DEVICE=cuda was requested but the GPU refuses to open — {}",
                    e.message
                )));
            }),
        },
        other => ENV_ERROR.with(|slot| {
            *slot.borrow_mut() = Some(crate::TensorError(format!(
                "unknown GALVA_DEVICE value `{other}` — expected auto, cpu, cuda"
            )));
        }),
    }
}

/// Pin creation to a CUDA device explicitly — `--device cuda` in words. The
/// open happens here because the user asked in words; a failure is returned
/// immediately rather than being stored as a hidden fallback.
pub fn select_cuda(ordinal: usize) -> Result<(), crate::TensorError> {
    let device = CudaDevice::open(ordinal).map_err(|e| {
        crate::TensorError(format!(
            "--device cuda was requested but the device refuses to open — {}",
            e.message
        ))
    })?;
    EXPLICIT_CPU.with(|c| c.set(false));
    EXPLICIT_AUTO.with(|c| c.set(false));
    CREATION_DEVICE.with(|d| *d.borrow_mut() = Some(Rc::new(device)));
    Ok(())
}

/// Pin creation to the host explicitly — `--device cpu` in words. Wins over
/// the environment and over `auto`, exactly as an explicit selection must.
pub fn select_cpu() {
    EXPLICIT_CPU.with(|c| c.set(true));
    EXPLICIT_AUTO.with(|c| c.set(false));
    CREATION_DEVICE.with(|d| *d.borrow_mut() = None);
}

/// Choose the measured auto policy explicitly. This matters because saying
/// `--device auto` must override `GALVA_DEVICE`, even though auto is also
/// the behavior when neither is present.
pub fn select_auto() {
    EXPLICIT_CPU.with(|c| c.set(false));
    EXPLICIT_AUTO.with(|c| c.set(true));
    CREATION_DEVICE.with(|d| *d.borrow_mut() = None);
    // A later explicit auto is a fresh resolution, not a replay of whatever an
    // earlier probe or environment fallback happened to find. Without this
    // reset, auto → cpu → auto silently became cpu forever.
    AUTO_PROBED.with(|p| p.set(false));
}

/// The selected creation device, if any — `None` means host placement. This
/// is lazy by contract: the environment is first read here, at tensor
/// creation time. Environment errors are cached and returned again on every
/// creation, so a failing machine cannot turn into a silent CPU placement
/// halfway through a program.
pub(crate) fn creation_device() -> Result<Option<Rc<CudaDevice>>, crate::TensorError> {
    if EXPLICIT_CPU.with(|c| c.get()) {
        return Ok(None);
    }
    if EXPLICIT_AUTO.with(|c| c.get()) {
        return Ok(probe_auto());
    }
    if let Some(device) = CREATION_DEVICE.with(|d| d.borrow().clone()) {
        return Ok(Some(device));
    }
    if !ENV_CONSULTED.with(|c| c.get()) {
        consult_environment();
    }
    if let Some(error) = ENV_ERROR.with(|e| e.borrow().clone()) {
        return Err(error);
    }
    Ok(CREATION_DEVICE.with(|d| d.borrow().clone()))
}

/// True when creation currently lands on a CUDA device.
pub fn cuda_selected() -> bool {
    CREATION_DEVICE.with(|d| d.borrow().is_some())
}
