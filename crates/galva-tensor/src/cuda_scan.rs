//! Device-side watch scan for CUDA tensors — ADR 0018 slice 5.
//!
//! The design in one paragraph: every tensor produced on the GPU is scanned
//! where it lives, by a small reduction kernel launched on the same stream
//! right after its producer — no copy, no synchronization, no host work per
//! operation. The kernel counts NaN / +Inf / -Inf into one slot of a device
//! arena, in program order; detection happens at natural synchronization
//! points (the end of a backward pass, any tensor copy to host, the end of
//! the program, arena wraparound), where one copy of the used arena region
//! answers for every operation of the step at once. Execution order equals
//! launch order on the single stream, so the earliest non-zero slot is the
//! operation that created the first non-finite value — the same report as
//! the synchronous scan, deferred in time, never in identity.

use std::cell::RefCell;
use std::rc::Rc;

use galva_cuda::{CudaBuffer, CudaModule, KernelArg};

use crate::watch::Site;
use crate::{Result, TensorError};

/// The scan kernel: grid-stride over the data, per-thread counters in
/// registers, one atomic per thread at the end — never per element, so a
/// fully-NaN tensor costs no serialization. Slot layout is three u32
/// counters at 16-byte stride: NaN, +Inf, -Inf.
fn scan_ptx() -> &'static str {
    r"
.version 8.0
.target sm_75
.address_size 64

.visible .entry scan_finite(
    .param .u64 scan_finite_data,
    .param .u64 scan_finite_flags,
    .param .u32 scan_finite_n
)
{
    .reg .u32 %r<16>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<4>;
    .reg .pred %p<8>;

    ld.param.u64 %rd1, [scan_finite_data];
    ld.param.u64 %rd2, [scan_finite_flags];
    ld.param.u32 %r1, [scan_finite_n];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r2, %r2, %r3, %r4;

    mov.u32 %r5, %nctaid.x;
    mul.lo.u32 %r5, %r5, %r3;

    mov.u32 %r7, 0;
    mov.u32 %r8, 0;
    mov.u32 %r9, 0;

LOOP:
    setp.ge.u32 %p1, %r2, %r1;
    @%p1 bra FINISH;

    mad.wide.u32 %rd3, %r2, 4, %rd1;
    ld.global.f32 %f1, [%rd3];

    setp.nan.f32 %p2, %f1, %f1;
    @%p2 add.u32 %r7, %r7, 1;
    setp.eq.f32 %p3, %f1, 0f7F800000;
    @%p3 add.u32 %r8, %r8, 1;
    setp.eq.f32 %p4, %f1, 0fFF800000;
    @%p4 add.u32 %r9, %r9, 1;

    add.u32 %r2, %r2, %r5;
    bra LOOP;

FINISH:
    setp.eq.u32 %p5, %r7, 0;
    @%p5 bra NO_NAN;
    atom.global.add.u32 %r12, [%rd2], %r7;
NO_NAN:
    setp.eq.u32 %p6, %r8, 0;
    @%p6 bra NO_POS;
    add.u64 %rd4, %rd2, 4;
    atom.global.add.u32 %r12, [%rd4], %r8;
NO_POS:
    setp.eq.u32 %p7, %r9, 0;
    @%p7 bra DONE;
    add.u64 %rd5, %rd2, 8;
    atom.global.add.u32 %r12, [%rd5], %r9;
DONE:
    ret;
}
"
}

/// Slots in the arena — one per scanned operation, 16 bytes each. 8192 slots
/// is 128 KiB of device memory, far beyond one step of any real model; the
/// wraparound drain exists for pathological single steps, not for training.
const CAP: usize = 8192;
const SLOT_BYTES: usize = 16;

/// What one pending scan must remember to report exactly: the operation,
/// its output length, and the provenance the interpreter had when the tensor
/// was born — the drain fires later, in a different context, so everything
/// the report needs is recorded here.
struct Pending {
    slot: usize,
    op_name: &'static str,
    len: usize,
    site: Option<Site>,
    step: u64,
    layer: Option<Rc<str>>,
    in_backward: bool,
    /// The producing operation's inputs, retained only in replay mode: the
    /// drain fires after the forward context is gone, so the autopsy's
    /// evidence must be kept alive. Retention is replay's cost, never
    /// watch's — outside replay this vec is empty (ADR 0018 slice 8).
    inputs: Vec<Rc<crate::Tensor>>,
}

struct Arena {
    buf: CudaBuffer,
    module: Rc<CudaModule>,
    used: usize,
    pending: Vec<Pending>,
}

thread_local! {
    static ARENA: RefCell<Option<Arena>> = const { RefCell::new(None) };
    /// The fault the drain found, waiting for the interpreter to pick up —
    /// the report's exact provenance, carried beside the error string
    /// because TensorError is a plain message by design.
    static FAULT: RefCell<Option<(Site, u64, bool)>> = const { RefCell::new(None) };
}

/// The recorded provenance of the deferred fault, taken once. The
/// interpreter reads this when a watch error surfaces on GPU: the span it
/// renders is the producing expression's, not whatever happens to be
/// evaluating when the drain fires.
pub fn take_fault() -> Option<(Site, u64, bool)> {
    FAULT.with(|f| f.borrow_mut().take())
}

fn scan_module(device: &galva_cuda::CudaDevice) -> Result<Rc<CudaModule>> {
    device
        .load_ptx(scan_ptx())
        .map(Rc::new)
        .map_err(|e| TensorError(format!("generated scan PTX was rejected - engine bug: {e}")))
}

/// Bump-allocate one zeroed slot and remember the provenance for it —
/// the shared half of every scan path. Returns the slot's device pointer:
/// kernels that count non-finite values in their own write loops (the
/// fused elementwise variants, ADR 0018 slice 5 phase 2) write their
/// atomics there directly, and the standalone scan kernel is launched with
/// it for everything else.
fn begin(len: usize, op_name: &'static str, inputs: &[Rc<crate::Tensor>]) -> Result<u64> {
    ARENA.with(|cell| {
        let mut cell = cell.borrow_mut();
        if cell.is_none() {
            return Err(TensorError(
                "the watch scan arena is not initialized — init_for is the entry, engine bug"
                    .to_string(),
            ));
        }
        let arena = cell.as_mut().expect("checked above");
        if arena.used >= CAP {
            // A single step produced more operations than the arena holds —
            // drain mid-step and start over. Correct, and never the shape of
            // real training: steps are far smaller than 8192 operations.
            drop(cell);
            drain()?;
            return begin(len, op_name, inputs);
        }
        let slot = arena.used;
        arena.used += 1;
        arena.pending.push(Pending {
            slot,
            op_name,
            len,
            site: crate::watch::current_site(),
            step: crate::watch::step(),
            layer: crate::watch::current_layer(),
            in_backward: crate::watch::in_backward_watch(),
            inputs: if crate::watch::replay() {
                inputs.to_vec()
            } else {
                Vec::new()
            },
        });
        Ok(arena.buf.device_ptr() + (slot * SLOT_BYTES) as u64)
    })
}

/// The device the arena lives on, initializing both on first use — the scan
/// kernel module is compiled once per process, the arena zeroed at birth.
fn ensure(device: &galva_cuda::CudaDevice) -> Result<()> {
    ARENA.with(|cell| {
        if cell.borrow().is_some() {
            return Ok(());
        }
        let buf = device
            .alloc(CAP * SLOT_BYTES)
            .map_err(|e| TensorError(format!("allocating the watch scan arena failed — {e}")))?;
        // The arena starts zeroed: counters are additive, and slots are
        // re-zeroed wholesale after every drain.
        buf.fill_u32(0)
            .map_err(|e| TensorError(format!("zeroing the watch scan arena failed — {e}")))?;
        let module = scan_module(device)?;
        *cell.borrow_mut() = Some(Arena {
            buf,
            module,
            used: 0,
            pending: Vec::new(),
        });
        Ok(())
    })
}

/// The fused-scan entry: allocate the slot for a kernel that counts in its
/// own write loop, hand it the device pointer to write its atomics into.
pub(crate) fn begin_fused(
    device: &galva_cuda::CudaDevice,
    len: usize,
    op_name: &'static str,
    inputs: &[Rc<crate::Tensor>],
) -> Result<u64> {
    ensure(device)?;
    begin(len, op_name, inputs)
}

/// Record one produced CUDA tensor for scanning: bump-allocate a slot,
/// launch the scan kernel behind the producer, remember the provenance.
/// The host does nothing else — no copy, no sync, the pipeline never drains
/// for watching.
pub(crate) fn record(
    buf: &CudaBuffer,
    len: usize,
    op_name: &'static str,
    inputs: &[Rc<crate::Tensor>],
) -> Result<()> {
    if len == 0 {
        return Ok(());
    }
    crate::census::tick("scan_kernel", len);
    let device = buf.device();
    let n = u32::try_from(len).map_err(|_| {
        TensorError(format!(
            "CUDA scan indexes in u32 — length {len} overflows; \
             this is a coverage limit, reported rather than truncated"
        ))
    })?;
    ensure(&device)?;
    let slot_ptr = begin(len, op_name, inputs)?;
    ARENA.with(|cell| {
        let cell = cell.borrow();
        let arena = cell.as_ref().expect("arena initialized above");
        let kernel = arena
            .module
            .kernel("scan_finite")
            .map_err(|e| TensorError(format!("scan_finite missing - engine bug: {e}")))?;
        let grid = len.div_ceil(128).min(64) as u32;
        kernel
            .launch(
                grid.max(1),
                128,
                &[
                    KernelArg::U64(buf.device_ptr()),
                    KernelArg::U64(slot_ptr),
                    KernelArg::U32(n),
                ],
            )
            .map_err(|e| TensorError(format!("CUDA scan launch failed - {e}")))?;
        Ok(())
    })
}

/// Read the used arena region back — one copy answering for every operation
/// since the last drain — and report the earliest non-zero slot in program
/// order. The copy is synchronous, which is exactly why this runs only at
/// natural synchronization points: it is the step's one sync, never the
/// operation's.
pub(crate) fn drain() -> Result<()> {
    ARENA.with(|cell| {
        let mut cell = cell.borrow_mut();
        let Some(arena) = cell.as_mut() else {
            return Ok(());
        };
        if arena.pending.is_empty() {
            return Ok(());
        }
        let used_bytes = arena.used * SLOT_BYTES;
        let bytes = arena
            .buf
            .copy_range_to_host(0, used_bytes)
            .map_err(|e| TensorError(format!("reading the watch scan arena failed — {e}")))?;
        let words: Vec<u32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let mut fault: Option<String> = None;
        for pending in &arena.pending {
            let base = pending.slot * (SLOT_BYTES / 4);
            let (nan, pos_inf, neg_inf) = (words[base], words[base + 1], words[base + 2]);
            if nan == 0 && pos_inf == 0 && neg_inf == 0 {
                continue;
            }
            let stats = crate::watch::ScanStats {
                len: pending.len,
                nan: nan as usize,
                pos_inf: pos_inf as usize,
                neg_inf: neg_inf as usize,
                ..Default::default()
            };
            if let Some(site) = &pending.site {
                FAULT.with(|f| {
                    *f.borrow_mut() = Some((site.clone(), pending.step, pending.in_backward));
                });
            }
            let mut body = crate::watch::deferred_report(
                &stats,
                pending.op_name,
                pending.step,
                pending.layer.as_deref(),
                pending.in_backward,
            );
            if crate::watch::replay() {
                body.push_str(&crate::watch::autopsy(&pending.inputs));
            }
            body.push_str(&crate::watch::replay_hint());
            fault = Some(body);
            break;
        }
        // Zero the used region for reuse — one memset per drain, amortized
        // over the whole step exactly like the copy.
        arena
            .buf
            .fill_range_u32(0, used_bytes, 0)
            .map_err(|e| TensorError(format!("re-zeroing the watch scan arena failed — {e}")))?;
        arena.used = 0;
        arena.pending.clear();
        match fault {
            Some(message) => Err(TensorError(message)),
            None => Ok(()),
        }
    })
}

/// The end of the program is a drain point: a forward-only run that never
/// copies a tensor back still gets its detection before exiting.
pub fn end_of_program() -> Result<()> {
    if !crate::watch::enabled() {
        return Ok(());
    }
    drain()
}

/// Drop every pending scan without reporting — the program-ended-either-way
/// reset. Without it, a run that errored before reaching a drain point
/// would leave its pending scans to be attributed to the next program in
/// the same process: wrong steps, wrong lines, wrong faults.
pub fn reset() {
    ARENA.with(|cell| {
        if let Some(arena) = cell.borrow_mut().as_mut() {
            arena.used = 0;
            arena.pending.clear();
        }
    });
    FAULT.with(|f| *f.borrow_mut() = None);
}
