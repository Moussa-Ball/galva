//! Device-side gradient norms for watch — ADR 0018 slice 5 consolidation.
//!
//! The transitional shape copied every named gradient across the bus each
//! step to square-and-sum it on the host — dozens of transfers per step, the
//! measured majority of watch's CUDA cost. The replacement keeps the values
//! where they live: a small reduction kernel accumulates each gradient's
//! squared norm on the device in f64, and one batched copy per step brings
//! the few dozen numbers back — not the megabytes.
//!
//! Honesty note on determinism: the per-thread partials are combined with
//! f64 atomics, whose ordering the hardware does not guarantee. The reorder
//! noise is around 1e-16 relative; the sentinel it feeds decides at a ratio
//! of 100×. Program values are never affected — norms exist only inside
//! watch's heuristic — so the language's determinism pillar is untouched.

use std::cell::RefCell;

use galva_cuda::KernelArg;

use crate::{Result, TensorError};

/// The batched squared-norm reduction: one kernel for every gradient of the
/// step. Block `b` owns table entry `b` — a (data pointer, length) pair —
/// its threads stride over the elements accumulating f64 partials in
/// registers, and each thread flushes once with an atomic. One launch, one
/// table copy in, one result copy out: the whole step's norms cost three
/// driver calls, not three per gradient.
fn norm_ptx() -> &'static str {
    r"
.version 8.0
.target sm_75
.address_size 64

.visible .entry norm_sq_batch(
    .param .u64 norm_sq_batch_table,
    .param .u64 norm_sq_batch_out
)
{
    .reg .u32 %r<8>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<4>;
    .reg .f64 %fd<6>;
    .reg .pred %p<4>;

    ld.param.u64 %rd1, [norm_sq_batch_table];
    ld.param.u64 %rd2, [norm_sq_batch_out];

    mov.u32 %r1, %ctaid.x;
    mad.wide.u32 %rd3, %r1, 16, %rd1;
    ld.global.u64 %rd4, [%rd3];
    ld.global.u32 %r2, [%rd3+8];

    mad.wide.u32 %rd5, %r1, 8, %rd2;

    mov.u32 %r3, %tid.x;
    mov.u32 %r4, %ntid.x;

    mov.f64 %fd1, 0d0000000000000000;

LOOP:
    setp.ge.u32 %p1, %r3, %r2;
    @%p1 bra FINISH;

    mad.wide.u32 %rd6, %r3, 4, %rd4;
    ld.global.f32 %f1, [%rd6];
    cvt.f64.f32 %fd2, %f1;
    fma.rn.f64 %fd1, %fd2, %fd2, %fd1;

    add.u32 %r3, %r3, %r4;
    bra LOOP;

FINISH:
    atom.global.add.f64 %fd3, [%rd5], %fd1;
    ret;
}
"
}

/// Room for 1024 norms per step — parameters of a real model number in the
/// dozens; the overflow error below exists for pathological graphs, not for
/// training.
const NORM_CAP: usize = 1024;

struct NormArena {
    out: galva_cuda::CudaBuffer,
    table: galva_cuda::CudaBuffer,
    module: std::rc::Rc<galva_cuda::CudaModule>,
}

thread_local! {
    static NORM_ARENA: RefCell<Option<NormArena>> = const { RefCell::new(None) };
}

/// Compute squared norms of CUDA-resident gradients in one batched pass:
/// the (pointer, length) table crosses once, one kernel launch reduces every
/// gradient, one copy brings every result back. `grads` is (buffer, element
/// count) in report order; the squared norms return in the same order.
pub(crate) fn squared_norms(grads: &[(&galva_cuda::CudaBuffer, usize)]) -> Result<Vec<f64>> {
    if grads.is_empty() {
        return Ok(Vec::new());
    }
    if grads.len() > NORM_CAP {
        return Err(TensorError(format!(
            "watch tracks up to {NORM_CAP} gradient norms per step — this graph has {}; \
             a coverage limit, reported rather than truncated",
            grads.len()
        )));
    }
    let device = grads[0].0.device();
    NORM_ARENA.with(|cell| {
        let mut cell = cell.borrow_mut();
        if cell.is_none() {
            let out = device
                .alloc(NORM_CAP * 8)
                .map_err(|e| TensorError(format!("allocating the norm arena failed — {e}")))?;
            let table = device
                .alloc(NORM_CAP * 16)
                .map_err(|e| TensorError(format!("allocating the norm table failed — {e}")))?;
            let module = device
                .load_ptx(norm_ptx())
                .map(std::rc::Rc::new)
                .map_err(|e| {
                    TensorError(format!("generated norm PTX was rejected - engine bug: {e}"))
                })?;
            *cell = Some(NormArena { out, table, module });
        }
        let arena = cell.as_mut().expect("initialized above");
        // The table: (u64 data pointer, u32 length, u32 padding) per entry.
        let mut table_host = Vec::with_capacity(grads.len() * 16);
        for (buf, len) in grads {
            let n = u32::try_from(*len).map_err(|_| {
                TensorError(format!(
                    "CUDA norm reduction indexes in u32 — length {len} overflows; \
                     a coverage limit, reported rather than truncated"
                ))
            })?;
            table_host.extend_from_slice(&buf.device_ptr().to_le_bytes());
            table_host.extend_from_slice(&n.to_le_bytes());
            table_host.extend_from_slice(&0u32.to_le_bytes());
        }
        // copy_from_host is exact-length by design: pad to the arena's size —
        // 16 KiB once per step is nothing, and exactness is the guardrail.
        table_host.resize(NORM_CAP * 16, 0);
        arena
            .table
            .copy_from_host(&table_host)
            .map_err(|e| TensorError(format!("writing the norm table failed — {e}")))?;
        // Zero exactly the slots this step uses — the atomics accumulate.
        arena
            .out
            .fill_range_u32(0, grads.len() * 8, 0)
            .map_err(|e| TensorError(format!("zeroing the norm arena failed — {e}")))?;
        let kernel = arena
            .module
            .kernel("norm_sq_batch")
            .map_err(|e| TensorError(format!("norm_sq_batch missing - engine bug: {e}")))?;
        kernel
            .launch(
                grads.len() as u32,
                128,
                &[
                    KernelArg::U64(arena.table.device_ptr()),
                    KernelArg::U64(arena.out.device_ptr()),
                ],
            )
            .map_err(|e| TensorError(format!("CUDA norm launch failed - {e}")))?;
        // The one copy of the step for every norm at once — synchronous,
        // which is also what guarantees the kernel above has finished.
        let bytes = arena
            .out
            .copy_range_to_host(0, grads.len() * 8)
            .map_err(|e| TensorError(format!("reading the norm arena failed — {e}")))?;
        Ok(bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes(*c))
            .collect())
    })
}
