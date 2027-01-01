//! CUDA dispatch for tensor ops — ADR 0017 slice 3.
//!
//! The design, plainly: PTX is **generated** in Rust, monomorphized per
//! (operation, rank) — the decomposition loop is unrolled at generation time,
//! so kernels hold named registers, never local-memory arrays. Elementwise
//! binary ops are exact IEEE operations per element (`add.rn` and friends),
//! which makes them byte-exact even across devices — the strongest possible
//! first family, and the proof that device parity needs no tolerance where
//! ordering plays no role.
//!
//! Device discipline: both operands CUDA-resident or the op errors in plain
//! words — mixing devices is never a silent transfer. Scalar promotion
//! (a rank-0 CPU constant meeting a CUDA tensor) is a device-placement
//! question, answered at the placement slice — not here, by design.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use galva_cuda::{CudaModule, KernelArg};

use crate::{Axis, Op, Result, Storage, Tensor, err, produced_cuda};

/// The widest rank the generated kernels decompose — beyond it the op says so
/// in words rather than truncating. Real Galva programs live at rank ≤ 4.
const MAX_RANK: usize = 8;

/// Every generated kernel assumes element counts and strides within u32 —
/// 4 billion f32 is 16 GB, four times the dev card's memory; the check is
/// against silent truncation, not against realistic shapes.
fn fits_u32(n: usize, what: &str) -> Result<u32> {
    u32::try_from(n).map_err(|_| {
        crate::TensorError(format!(
            "CUDA elementwise kernels index in u32 — {what} of {n} overflows; \
             this is a coverage limit, reported rather than truncated"
        ))
    })
}

/// The one GPU-memory exhaustion message. Every driver out-of-memory failure
/// funnels here — creation, forward temporaries and backward temporaries alike — so
/// the user never has to decode which internal buffer happened to be the one
/// that did not fit. The byte count is the allocation's true size; the value
/// count is the logical f32 count it carries.
pub(crate) fn gpu_memory_error(values: usize, bytes: usize) -> crate::TensorError {
    let mib = bytes as f64 / (1024.0 * 1024.0);
    crate::TensorError(format!(
        "a tensor of {values} values ({mib:.1} MiB) does not fit in GPU memory — run with `--device cpu`, or set `GALVA_DEVICE=cpu` for a compiled program"
    ))
}

/// Allocate device storage for `values` f32 elements, with the crate-wide
/// out-of-memory wording and checked byte arithmetic.
pub(crate) fn alloc_f32(
    device: &galva_cuda::CudaDevice,
    values: usize,
) -> Result<galva_cuda::CudaBuffer> {
    let bytes = values.checked_mul(4).ok_or_else(|| {
        crate::TensorError(format!(
            "a tensor of {values} values is too large to address — its byte size overflows usize"
        ))
    })?;
    device.alloc(bytes.max(4)).map_err(|error| {
        if error.is_out_of_memory() {
            gpu_memory_error(values, bytes)
        } else {
            crate::TensorError(format!(
                "allocating {values} values on the GPU failed — {}",
                error.message
            ))
        }
    })
}

/// The scalar core of each binary operation in PTX, reading `%f1`/`%f2`,
/// writing `%f3`. Comparisons mirror Rust's float semantics exactly: ordered
/// comparisons are false when unordered — except `!=`, which is true — and
/// `neu` is the precise spelling of that law.
fn binary_core(op: &Op) -> Option<&'static str> {
    Some(match op {
        Op::Add => "add.rn.f32 %f3, %f1, %f2;",
        Op::Sub => "sub.rn.f32 %f3, %f1, %f2;",
        Op::Mul => "mul.rn.f32 %f3, %f1, %f2;",
        Op::Div => "div.rn.f32 %f3, %f1, %f2;",
        Op::CmpLt => "setp.lt.f32 %p2, %f1, %f2;\n    selp.f32 %f3, 0f3F800000, 0f00000000, %p2;",
        Op::CmpLtEq => "setp.le.f32 %p2, %f1, %f2;\n    selp.f32 %f3, 0f3F800000, 0f00000000, %p2;",
        Op::CmpGt => "setp.gt.f32 %p2, %f1, %f2;\n    selp.f32 %f3, 0f3F800000, 0f00000000, %p2;",
        Op::CmpGtEq => "setp.ge.f32 %p2, %f1, %f2;\n    selp.f32 %f3, 0f3F800000, 0f00000000, %p2;",
        Op::CmpEq => "setp.eq.f32 %p2, %f1, %f2;\n    selp.f32 %f3, 0f3F800000, 0f00000000, %p2;",
        Op::CmpNotEq => {
            "setp.neu.f32 %p2, %f1, %f2;\n    selp.f32 %f3, 0f3F800000, 0f00000000, %p2;"
        }
        _ => return None,
    })
}

fn binary_op_key(op: &Op) -> &'static str {
    match op {
        Op::Add => "add",
        Op::Sub => "sub",
        Op::Mul => "mul",
        Op::Div => "div",
        Op::CmpLt => "cmplt",
        Op::CmpLtEq => "cmple",
        Op::CmpGt => "cmpgt",
        Op::CmpGtEq => "cmpge",
        Op::CmpEq => "cmpeq",
        Op::CmpNotEq => "cmpne",
        _ => "unknown",
    }
}

/// Generate the PTX of one monomorphized elementwise kernel: the modulo
/// decomposition of the flat output index is unrolled at generation time —
/// registers throughout, nothing in local memory.
fn binary_ptx(name: &str, core: &str, rank: usize, watch: bool) -> String {
    let mut params = String::new();
    for pos in 0..rank {
        params.push_str(&format!(
            "    .param .u32 {name}_sz{pos},\n    .param .u32 {name}_as{pos},\n    .param .u32 {name}_bs{pos},\n"
        ));
    }
    if watch {
        params.push_str(&format!("    .param .u64 {name}_flags,\n"));
    }
    // Strip the trailing comma of the final parameter line.
    if !params.is_empty() {
        params.pop();
        params.pop();
        params.push('\n');
    }
    let trailing_comma = if rank > 0 || watch { "," } else { "" };
    let epilogue = if watch {
        watch_epilogue(name, "%rd6")
    } else {
        String::new()
    };
    let (ureg, dreg, preg) = if watch {
        ("%r<14>", "%rd<8>", "%p<6>")
    } else {
        ("%r<12>", "%rd<6>", "%p<3>")
    };

    let mut walk = String::new();
    for pos in (0..rank).rev() {
        walk.push_str(&format!(
            "    ld.param.u32 %r8, [{name}_sz{pos}];\n\
            \x20   ld.param.u32 %r9, [{name}_as{pos}];\n\
            \x20   ld.param.u32 %r10, [{name}_bs{pos}];\n\
            \x20   rem.u32 %r11, %r5, %r8;\n\
            \x20   div.u32 %r5, %r5, %r8;\n\
            \x20   mad.lo.u32 %r6, %r11, %r9, %r6;\n\
            \x20   mad.lo.u32 %r7, %r11, %r10, %r7;\n"
        ));
    }

    format!(
        r".version 8.0
.target sm_75
.address_size 64

.visible .entry {name}(
    .param .u64 {name}_out,
    .param .u64 {name}_a,
    .param .u64 {name}_b,
    .param .u32 {name}_n{trailing_comma}
{params})
{{
    .reg .u32 {ureg};
    .reg .u64 {dreg};
    .reg .f32 %f<4>;
    .reg .pred {preg};

    ld.param.u64 %rd1, [{name}_out];
    ld.param.u64 %rd2, [{name}_a];
    ld.param.u64 %rd3, [{name}_b];
    ld.param.u32 %r1, [{name}_n];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r2, %r2, %r3, %r4;

    setp.ge.u32 %p1, %r2, %r1;
    @%p1 bra DONE;

    mov.u32 %r5, %r2;
    mov.u32 %r6, 0;
    mov.u32 %r7, 0;
{walk}
    mad.wide.u32 %rd4, %r6, 4, %rd2;
    ld.global.f32 %f1, [%rd4];
    mad.wide.u32 %rd5, %r7, 4, %rd3;
    ld.global.f32 %f2, [%rd5];

    {core}

    mad.wide.u32 %rd4, %r2, 4, %rd1;
    st.global.f32 [%rd4], %f3;
{epilogue}
DONE:
    ret;
}}
"
    )
}

/// The cache key: device ordinal, operation, rank — one JIT compilation per triple.
type ModuleKey = (u64, String, usize);

/// Generate a monomorphized gather kernel — the device twin of `arrange`'s
/// general path: every output element copies one input element, the source
/// index computed by the same stride mathematics as broadcasting reads it.
/// Expansion (an axis present in the output but size-one or absent in the
/// input) is stride zero again — one law covers movement and broadcast.
fn gather_ptx(name: &str, rank: usize) -> String {
    let mut params = String::new();
    for pos in 0..rank {
        params.push_str(&format!(
            "    .param .u32 {name}_sz{pos},\n    .param .u32 {name}_st{pos},\n"
        ));
    }
    if !params.is_empty() {
        params.pop();
        params.pop();
        params.push('\n');
    }
    let trailing_comma = if rank > 0 { "," } else { "" };

    let mut walk = String::new();
    for pos in (0..rank).rev() {
        walk.push_str(&format!(
            "    ld.param.u32 %r8, [{name}_sz{pos}];\n\
           \x20   ld.param.u32 %r9, [{name}_st{pos}];\n\
           \x20   rem.u32 %r10, %r5, %r8;\n\
           \x20   div.u32 %r5, %r5, %r8;\n\
           \x20   mad.lo.u32 %r6, %r10, %r9, %r6;\n"
        ));
    }

    format!(
        r".version 8.0
.target sm_75
.address_size 64

.visible .entry {name}(
    .param .u64 {name}_out,
    .param .u64 {name}_in,
    .param .u32 {name}_n{trailing_comma}
{params})
{{
    .reg .u32 %r<12>;
    .reg .u64 %rd<5>;
    .reg .f32 %f1;
    .reg .pred %p1;

    ld.param.u64 %rd1, [{name}_out];
    ld.param.u64 %rd2, [{name}_in];
    ld.param.u32 %r1, [{name}_n];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r2, %r2, %r3, %r4;

    setp.ge.u32 %p1, %r2, %r1;
    @%p1 bra DONE;

    mov.u32 %r5, %r2;
    mov.u32 %r6, 0;
{walk}
    mad.wide.u32 %rd3, %r6, 4, %rd2;
    ld.global.f32 %f1, [%rd3];
    mad.wide.u32 %rd4, %r2, 4, %rd1;
    st.global.f32 [%rd4], %f1;

DONE:
    ret;
}}
"
    )
}

thread_local! {
    // Kernel modules are immutable once loaded; the cache lives for the thread's
    // lifetime, exactly like the driver libraries — one compilation per (op, rank),
    // never global mutable state: the engine is single-threaded by design.
    static MODULES: RefCell<HashMap<ModuleKey, Rc<CudaModule>>> =
        RefCell::new(HashMap::new());
}

/// Load (once) the monomorphized kernel module for this op and rank on this device.
fn module_for(
    device: &galva_cuda::CudaDevice,
    op: &Op,
    rank: usize,
    watch: bool,
) -> Result<(Rc<CudaModule>, String)> {
    let key_str = if watch {
        format!("{}_w", binary_op_key(op))
    } else {
        binary_op_key(op).to_string()
    };
    let name = format!("ew_{key_str}_r{rank}");
    let device_key = device.ordinal() as u64;
    let cached = MODULES.with(|m| {
        m.borrow()
            .get(&(device_key, key_str.clone(), rank))
            .cloned()
    });
    if let Some(module) = cached {
        return Ok((module, name));
    }
    let core =
        binary_core(op).expect("binary_core covers every dispatched op - dispatch bug otherwise");
    let ptx = binary_ptx(&name, core, rank, watch);
    let module = Rc::new(device.load_ptx(&ptx).map_err(|e| {
        crate::TensorError(format!(
            "generated PTX for {name} was rejected - engine bug: {e}"
        ))
    })?);
    MODULES.with(|m| {
        m.borrow_mut()
            .insert((device_key, key_str.clone(), rank), module.clone())
    });
    Ok((module, name))
}

/// Elementwise binary op on two CUDA-resident tensors — the mirror of the CPU
/// general path: same broadcast semantics (stride zero where an axis is absent
/// or size one), same odometer mathematics, computed per thread instead of
/// incrementally. Byte-exact against the CPU kernel element for element.
pub(crate) fn binary_cuda(
    a: &Rc<Tensor>,
    b: &Rc<Tensor>,
    op: Op,
    axes: &[Axis],
) -> Result<Rc<Tensor>> {
    let rank = axes.len();
    if rank > MAX_RANK {
        return err(format!(
            "CUDA elementwise kernels decompose up to rank {MAX_RANK} - this broadcast has rank {rank}; \
             reported rather than truncated"
        ));
    }
    let (Storage::Cuda(a_buf), Storage::Cuda(b_buf)) = (&a.storage, &b.storage) else {
        return err("binary_cuda reached with CPU storage - dispatch bug in the engine");
    };
    let device = a_buf.device();
    let len: usize = axes.iter().map(|x| x.size).product();
    fits_u32(len, "output element count")?;

    // Stride tables, exactly as the CPU general path computes them: a step in
    // elements per output axis position, zero where the operand does not vary.
    let a_strides = a.strides();
    let b_strides = b.strides();
    let mut a_step = vec![0usize; rank];
    let mut b_step = vec![0usize; rank];
    for (pos, axis) in axes.iter().enumerate() {
        if let Some(p) = a.axis_index(&axis.name)
            && a.axes[p].size != 1
        {
            a_step[pos] = a_strides[p];
        }
        if let Some(p) = b.axis_index(&axis.name)
            && b.axes[p].size != 1
        {
            b_step[pos] = b_strides[p];
        }
    }

    let out_buf = alloc_f32(&device, len)?;

    // The fused watch variant counts in its own write loop — the slot is
    // allocated before the launch because the kernel needs its address.
    let fused = crate::watch::enabled() && len > 0;
    let slot_ptr = if fused {
        Some(crate::cuda_scan::begin_fused(
            &device,
            len,
            op.name(),
            &[a.clone(), b.clone()],
        )?)
    } else {
        None
    };

    if len > 0 {
        let (module, name) = module_for(&device, &op, rank, fused)?;
        let kernel = module
            .kernel(&name)
            .map_err(|e| crate::TensorError(format!("kernel {name} missing - engine bug: {e}")))?;
        let mut args = vec![
            KernelArg::U64(out_buf.device_ptr()),
            KernelArg::U64(a_buf.device_ptr()),
            KernelArg::U64(b_buf.device_ptr()),
            KernelArg::U32(len as u32),
        ];
        for pos in 0..rank {
            args.push(KernelArg::U32(fits_u32(axes[pos].size, "axis size")?));
            args.push(KernelArg::U32(fits_u32(a_step[pos], "stride")?));
            args.push(KernelArg::U32(fits_u32(b_step[pos], "stride")?));
        }
        if let Some(slot) = slot_ptr {
            args.push(KernelArg::U64(slot));
        }
        kernel
            .launch(len.div_ceil(128) as u32, 128, &args)
            .map_err(|e| crate::TensorError(format!("CUDA elementwise launch failed - {e}")))?;
    }

    let scan = if fused {
        crate::CudaScan::Fused
    } else {
        crate::CudaScan::Scan
    };
    produced_cuda(op, vec![a.clone(), b.clone()], axes.to_vec(), out_buf, scan)
}

/// Data movement on-device — the CUDA path of `arrange`'s general case.
/// One generalized gather kernel, monomorphized per rank, copies each output
/// element from its strided source position. Bit-exact trivially: a copy is
/// a copy, on every device in the world.
pub(crate) fn arrange_cuda(tensor: &Rc<Tensor>, axes: &[Axis]) -> Result<Rc<Tensor>> {
    let out_buf = arrange_cuda_buffer(tensor, axes)?;
    produced_cuda(
        Op::Arrange {
            axes: axes.to_vec(),
        },
        vec![tensor.clone()],
        axes.to_vec(),
        out_buf,
        crate::CudaScan::Scan,
    )
}

/// The gather machinery of `arrange_cuda` without the node — for callers like
/// contraction whose final tensor carries a different operation.
pub(crate) fn arrange_cuda_buffer(
    tensor: &Rc<Tensor>,
    axes: &[Axis],
) -> Result<galva_cuda::CudaBuffer> {
    let rank = axes.len();
    if rank > MAX_RANK {
        return err(format!(
            "CUDA gather kernels decompose up to rank {MAX_RANK} - this arrange has rank {rank}"
        ));
    }
    let Storage::Cuda(in_buf) = &tensor.storage else {
        return err("arrange_cuda reached with CPU storage - dispatch bug in the engine");
    };
    let device = in_buf.device();
    let out_len: usize = axes.iter().map(|x| x.size).product();
    fits_u32(out_len, "arrange output length")?;

    // Input strides in output positions — zero where the input does not vary,
    // exactly the CPU general path's arithmetic.
    let in_strides = tensor.strides();
    let mut step = vec![0usize; rank];
    for (pos, axis) in axes.iter().enumerate() {
        if let Some(in_pos) = tensor.axis_index(&axis.name)
            && tensor.axes[in_pos].size != 1
        {
            step[pos] = in_strides[in_pos];
        }
    }

    let out_buf = alloc_f32(&device, out_len)?;

    if out_len > 0 {
        let key_str = "gather".to_string();
        let name = format!("gather_r{rank}");
        let device_key = device.ordinal() as u64;
        let cached = MODULES.with(|m| {
            m.borrow()
                .get(&(device_key, key_str.clone(), rank))
                .cloned()
        });
        let module = match cached {
            Some(m) => m,
            None => {
                let ptx = gather_ptx(&name, rank);
                let module = Rc::new(device.load_ptx(&ptx).map_err(|e| {
                    crate::TensorError(format!("generated gather PTX rejected - engine bug: {e}"))
                })?);
                MODULES.with(|m| {
                    m.borrow_mut()
                        .insert((device_key, key_str.clone(), rank), module.clone())
                });
                module
            }
        };
        let kernel = module
            .kernel(&name)
            .map_err(|e| crate::TensorError(format!("kernel {name} missing - engine bug: {e}")))?;
        let mut args = vec![
            KernelArg::U64(out_buf.device_ptr()),
            KernelArg::U64(in_buf.device_ptr()),
            KernelArg::U32(out_len as u32),
        ];
        for pos in 0..rank {
            args.push(KernelArg::U32(fits_u32(axes[pos].size, "axis size")?));
            args.push(KernelArg::U32(fits_u32(step[pos], "stride")?));
        }
        kernel
            .launch((out_len as u32).div_ceil(128), 128, &args)
            .map_err(|e| crate::TensorError(format!("CUDA gather launch failed - {e}")))?;
    }

    Ok(out_buf)
}

/// Batched canonical matmul through cuBLAS — contraction's arithmetic heart on
/// device. Operands arrive already canonicalized contiguous on-device (the
/// arrange kernels did that without a host round-trip), batch × m×k times
/// batch × k×n into batch × m×n. Accumulation order inside cuBLAS is the
/// library's own — run-to-run deterministic, and cross-device inside the
/// documented tolerance, which is exactly what the tolerance exists for.
pub(crate) fn sgemm_canonical(
    a_flat: &Rc<Tensor>,
    b_flat: &Rc<Tensor>,
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
) -> Result<galva_cuda::CudaBuffer> {
    let (Storage::Cuda(a_buf), Storage::Cuda(b_buf)) = (&a_flat.storage, &b_flat.storage) else {
        return err("sgemm_canonical reached with CPU storage - dispatch bug in the engine");
    };
    let device = a_buf.device();
    let out_len = batch * m * n;
    let out_buf = alloc_f32(&device, out_len)?;
    if out_len == 0 {
        return Ok(out_buf);
    }
    galva_cuda::sgemm_batched_row_major(
        &device,
        galva_cuda::GemmShape { m, n, k, batch },
        a_buf,
        b_buf,
        &out_buf,
    )
    .map_err(|e| crate::TensorError(format!("cuBLAS contraction failed - {e}")))?;
    Ok(out_buf)
}

/// Reductions on device — sum and mean over named axes. The design deserves
/// its explanation: rather than walking strided fibers with per-axis metadata,
/// the input is first arranged canonical (kept axes in order, reduced axes
/// last in their original mutual order) — on-device, through the proven gather
/// — after which every fiber is one contiguous block. The kernel is then
/// trivially auditable: one thread per output element, the block summed in
/// sequential order.
///
/// Bit-exactness against the CPU oracle is preserved, and the reason is worth
/// writing down: within one fiber the CPU accumulates in input-flat order,
/// which is the reduced axes' odometer in their original relative order;
/// canonicalization preserves exactly that relative order, so the contiguous
/// walk is the same additions in the same sequence — ordering freedom never
/// enters. Mean divides by the count after the full sum, exactly as the CPU
/// does — a division, not a reciprocal multiply, because bits are the point.
/// The scalar core of each unary operation in PTX, reading `%f1`, writing
/// `%f3`, with `%f4` free as scratch. The honest split, written down per ADR
/// 0017: `neg`/`relu`/`sqrt` are exact IEEE operations — byte-exact across
/// devices. The transcendentals ride the hardware approximation units
/// (`ex2`/`lg2`/`tanh`/`sin`/`cos`), which are *not* the correctly-rounded
/// results libm produces on the host — these are the tolerance-documented
/// family, and the tests measure the actual worst-case gap rather than
/// quoting a datasheet. `pow` follows the classic `ex2(e·lg2(x))` identity:
/// correct on the positive domain the standard library actually uses (rope's
/// `theta ** pairs`, variance scaling), silent on negatives — the caveat is
/// written in the tolerance notes, not discovered by a user.
fn unary_core(op: &Op) -> Option<String> {
    Some(match op {
        Op::Neg => "neg.f32 %f3, %f1;".to_string(),
        Op::Relu => "max.f32 %f3, %f1, 0f00000000;".to_string(),
        Op::Sqrt => "sqrt.rn.f32 %f3, %f1;".to_string(),
        Op::Abs => "abs.f32 %f3, %f1;".to_string(),
        // exp(x) = 2^(x·log2 e) — one exact multiply, then the hardware unit.
        Op::Exp => "mul.rn.f32 %f4, %f1, 0f3FB8AA3B;\n    ex2.approx.f32 %f3, %f4;".to_string(),
        // ln(x) = log2(x)·ln 2.
        Op::Log => "lg2.approx.f32 %f4, %f1;\n    mul.rn.f32 %f3, %f4, 0f3F317218;".to_string(),
        Op::Tanh => "tanh.approx.f32 %f3, %f1;".to_string(),
        Op::Sin => "sin.approx.f32 %f3, %f1;".to_string(),
        Op::Cos => "cos.approx.f32 %f3, %f1;".to_string(),
        // 1/(1+e^-x) — the divide is correctly rounded; the exponential is not.
        Op::Sigmoid => concat!(
            "neg.f32 %f4, %f1;\n    mul.rn.f32 %f4, %f4, 0f3FB8AA3B;\n    ex2.approx.f32 %f4, %f4;\n    ",
            "add.rn.f32 %f4, %f4, 0f3F800000;\n    div.rn.f32 %f3, 0f3F800000, %f4;"
        ).to_string(),
        Op::PowConst(exponent) => {
            let bits = format!("0f{:08X}", exponent.to_bits());
            format!(
                "lg2.approx.f32 %f4, %f1;\n    mul.rn.f32 %f4, %f4, {bits};\n    ex2.approx.f32 %f3, %f4;"
            )
        }
        Op::PowBase(base) => {
            // lg2(base) is a host-side constant — exact folding at generation
            // time, then one multiply and the hardware unit per element.
            let bits = format!("0f{:08X}", base.log2().to_bits());
            format!("mul.rn.f32 %f4, %f1, {bits};\n    ex2.approx.f32 %f3, %f4;")
        }
        _ => return None,
    })
}

/// Cache-key spelling of a unary op — constants included, because
/// `pow_const(2)` and `pow_const(0.5)` are different kernels.
fn unary_op_key(op: &Op) -> String {
    match op {
        Op::PowConst(e) => format!("powc{:08X}", e.to_bits()),
        Op::PowBase(b) => format!("powb{:08X}", b.to_bits()),
        other => format!("{other:?}").to_lowercase(),
    }
}

/// Unary kernels are flat maps — storage is always dense row-major, so no
/// decomposition exists at all: one thread per element, one load, the scalar
/// core, one store. The simplest kernel shape in the engine.
/// The fused finite-check epilogue of the watch variants: three predicates
/// per written value — never executed atomics on the happy path, the one
/// classification that matters on the fault path — counting into the scan
/// slot exactly as the standalone scan kernel does. A handful of ALU
/// instructions on a memory-bound kernel; the SPEC's "fused into existing
/// kernels" verbatim. The non-finite-everywhere pathology serializes
/// atomics, and that is fine: it is the fault path, which ends the run.
fn watch_epilogue(name: &str, flags_reg: &str) -> String {
    format!(
        "    ld.param.u64 {flags_reg}, [{name}_flags];\n\
             \x20   setp.nan.f32 %p2, %f3, %f3;\n\
             \x20   @%p2 atom.global.add.u32 %r7, [{flags_reg}], 1;\n\
             \x20   setp.eq.f32 %p3, %f3, 0f7F800000;\n\
             \x20   @%p3 atom.global.add.u32 %r7, [{flags_reg}+4], 1;\n\
             \x20   setp.eq.f32 %p4, %f3, 0fFF800000;\n\
             \x20   @%p4 atom.global.add.u32 %r7, [{flags_reg}+8], 1;\n"
    )
}

fn unary_ptx(name: &str, core: &str, watch: bool) -> String {
    let (flags_param, epilogue, regs) = if watch {
        (
            format!(
                "    .param .u64 {name}_flags,
"
            ),
            watch_epilogue(name, "%rd5"),
            ("    .reg .u32 %r<8>;
    .reg .u64 %rd<6>;
    .reg .f32 %f<6>;
    .reg .pred %p<6>;"),
        )
    } else {
        (
            String::new(),
            String::new(),
            ("    .reg .u32 %r<8>;
    .reg .u64 %rd<5>;
    .reg .f32 %f<6>;
    .reg .pred %p<3>;"),
        )
    };
    // Parameter order is fixed: flags last when present — the launch sites
    // marshal exactly this order.
    let params = if watch {
        format!(
            "    .param .u64 {name}_out,
    .param .u64 {name}_in,
    .param .u32 {name}_len,
{flags_param}"
        )
    } else {
        format!(
            "    .param .u64 {name}_out,
    .param .u64 {name}_in,
    .param .u32 {name}_len
"
        )
    };
    // Strip the trailing comma of the final parameter line.
    let params = {
        let mut p = params;
        while p.ends_with('\n') || p.ends_with(',') {
            p.pop();
        }
        p.push('\n');
        p
    };
    format!(
        r"
.version 8.0
.target sm_75
.address_size 64

.visible .entry {name}(
{params})
{{
{regs}

    ld.param.u64 %rd1, [{name}_out];
    ld.param.u64 %rd2, [{name}_in];
    ld.param.u32 %r1, [{name}_len];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r2, %r2, %r3, %r4;

    setp.ge.u32 %p1, %r2, %r1;
    @%p1 bra DONE;

    mad.wide.u32 %rd3, %r2, 4, %rd2;
    ld.global.f32 %f1, [%rd3];
    {core}
    mad.wide.u32 %rd4, %r2, 4, %rd1;
    st.global.f32 [%rd4], %f3;
{epilogue}
DONE:
    ret;
}}
"
    )
}

/// Elementwise unary op on a CUDA-resident tensor - flat, orderless, exact or
/// tolerance-documented per the op (see `unary_core`).
pub(crate) fn unary_cuda(x: &Rc<Tensor>, op: Op) -> Result<Rc<Tensor>> {
    let Storage::Cuda(in_buf) = &x.storage else {
        return err("unary_cuda on a CPU tensor - dispatch bug");
    };
    let len = x.len();
    let device = in_buf.device();
    let out_buf = alloc_f32(&device, len)?;
    // The fused watch variant counts non-finite values in its own write
    // loop — no scan kernel behind it at all (ADR 0018 slice 5 phase 2).
    // The slot is allocated before the launch because the kernel needs its
    // address as an argument.
    let fused = crate::watch::enabled() && len > 0;
    let slot_ptr = if fused {
        Some(crate::cuda_scan::begin_fused(
            &device,
            len,
            op.name(),
            std::slice::from_ref(x),
        )?)
    } else {
        None
    };
    if len > 0 {
        let key = if fused {
            format!("{}_w", unary_op_key(&op))
        } else {
            unary_op_key(&op).to_string()
        };
        let name = format!("un_{key}");
        let device_key = device.ordinal() as u64;
        let cache_key = (device_key, key.clone(), 0);
        let cached = MODULES.with(|m| m.borrow().get(&cache_key).cloned());
        let module = match cached {
            Some(m) => m,
            None => {
                let core = unary_core(&op)
                    .expect("unary_core covers every dispatched op - dispatch bug otherwise");
                let module = Rc::new(device.load_ptx(&unary_ptx(&name, &core, fused)).map_err(
                    |e| {
                        crate::TensorError(format!(
                            "generated PTX for {name} was rejected - engine bug: {e}"
                        ))
                    },
                )?);
                MODULES.with(|m| m.borrow_mut().insert(cache_key, module.clone()));
                module
            }
        };
        let kernel = module
            .kernel(&name)
            .map_err(|e| crate::TensorError(format!("kernel {name} missing - engine bug: {e}")))?;
        let mut args = vec![
            KernelArg::U64(out_buf.device_ptr()),
            KernelArg::U64(in_buf.device_ptr()),
            KernelArg::U32(len as u32),
        ];
        if let Some(slot) = slot_ptr {
            args.push(KernelArg::U64(slot));
        }
        kernel
            .launch((len as u32).div_ceil(128), 128, &args)
            .map_err(|e| crate::TensorError(format!("CUDA unary launch failed - {e}")))?;
    }
    let scan = if fused {
        crate::CudaScan::Fused
    } else {
        crate::CudaScan::Scan
    };
    produced_cuda(op, vec![x.clone()], x.axes.clone(), out_buf, scan)
}

/// Softmax over one axis - one thread per fiber, the CPU's exact three-pass
/// structure (max, exponentiate-and-sum, divide). Not fused-elementwise
/// composition: the intermediate never materializes, and the accumulation
/// order is the CPU's own. The exponential rides the hardware unit, so this
/// is tolerance-documented - but everything except `exp` is exact IEEE.
fn softmax_ptx() -> &'static str {
    r"
.version 8.0
.target sm_75
.address_size 64

// out/in same length; fibers indexed by (outer, inner) decomposition exactly
// like the CPU: base = outer*size*inner + inner_i, stride inner along the axis.
.visible .entry softmax_f32(
    .param .u64 softmax_f32_out,
    .param .u64 softmax_f32_in,
    .param .u32 softmax_f32_cells,
    .param .u32 softmax_f32_size,
    .param .u32 softmax_f32_inner
)
{
    .reg .u32 %r<16>;
    .reg .u64 %rd<6>;
    .reg .f32 %f<10>;
    .reg .pred %p<4>;

    ld.param.u64 %rd1, [softmax_f32_out];
    ld.param.u64 %rd2, [softmax_f32_in];
    ld.param.u32 %r1, [softmax_f32_cells];
    ld.param.u32 %r2, [softmax_f32_size];
    ld.param.u32 %r3, [softmax_f32_inner];

    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ntid.x;
    mov.u32 %r6, %tid.x;
    mad.lo.u32 %r4, %r4, %r5, %r6;
    setp.ge.u32 %p1, %r4, %r1;
    @%p1 bra DONE;

    // cell -> (o, i) decomposition, then base = o*size*inner + i.
    div.u32 %r7, %r4, %r3;
    rem.u32 %r8, %r4, %r3;
    mad.lo.u32 %r9, %r7, %r2, 0;
    mad.lo.u32 %r9, %r9, %r3, %r8;   // r9 = base element index

    // pass 1 - max along the fiber.
    mov.u32 %r10, 0;
    mov.f32 %f1, 0fFF800000;         // -inf
MAXLOOP:
    setp.ge.u32 %p2, %r10, %r2;
    @%p2 bra EXPPRE;
    mad.lo.u32 %r11, %r10, %r3, %r9;
    mad.wide.u32 %rd3, %r11, 4, %rd2;
    ld.global.f32 %f2, [%rd3];
    max.f32 %f1, %f1, %f2;
    add.u32 %r10, %r10, 1;
    bra MAXLOOP;

EXPPRE:
    // pass 2 - write exp(x - max) into out, sum in input order.
    mov.u32 %r10, 0;
    mov.f32 %f3, 0f00000000;
EXPLOOP:
    setp.ge.u32 %p2, %r10, %r2;
    @%p2 bra DIVPRE;
    mad.lo.u32 %r11, %r10, %r3, %r9;
    mad.wide.u32 %rd3, %r11, 4, %rd2;
    ld.global.f32 %f2, [%rd3];
    sub.rn.f32 %f4, %f2, %f1;
    mul.rn.f32 %f4, %f4, 0f3FB8AA3B;
    ex2.approx.f32 %f4, %f4;
    mad.wide.u32 %rd4, %r11, 4, %rd1;
    st.global.f32 [%rd4], %f4;
    add.rn.f32 %f3, %f3, %f4;
    add.u32 %r10, %r10, 1;
    bra EXPLOOP;

DIVPRE:
    // pass 3 - divide through by the total.
    mov.u32 %r10, 0;
DIVLOOP:
    setp.ge.u32 %p2, %r10, %r2;
    @%p2 bra DONE;
    mad.lo.u32 %r11, %r10, %r3, %r9;
    mad.wide.u32 %rd4, %r11, 4, %rd1;
    ld.global.f32 %f4, [%rd4];
    div.rn.f32 %f4, %f4, %f3;
    st.global.f32 [%rd4], %f4;
    add.u32 %r10, %r10, 1;
    bra DIVLOOP;

DONE:
    ret;
}
"
}

/// Softmax on CUDA-resident input — fiber decomposition mirrors the CPU
/// exactly, so the only divergence is the exponential's hardware rounding.
/// The sentinel-statistics kernel: one pass over the data counting exact
/// zeros and accumulating the sum of squares — per-thread partials in
/// registers, one atomic per thread at the end. It runs at the step boundary
/// over only the relu and softmax outputs (ADR 0018 slice 7): never fused
/// into production, never per-operation in the hot path.
fn stats_ptx() -> &'static str {
    r"
.version 8.0
.target sm_75
.address_size 64

.visible .entry stats_reduce(
    .param .u64 stats_reduce_data,
    .param .u64 stats_reduce_out,
    .param .u32 stats_reduce_n
)
{
    .reg .u32 %r<12>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<8>;
    .reg .pred %p<6>;

    ld.param.u64 %rd1, [stats_reduce_data];
    ld.param.u64 %rd2, [stats_reduce_out];
    ld.param.u32 %r1, [stats_reduce_n];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r2, %r2, %r3, %r4;

    mov.u32 %r5, %nctaid.x;
    mul.lo.u32 %r5, %r5, %r3;

    mov.u32 %r7, 0;
    mov.f32 %f2, 0f00000000;

LOOP:
    setp.ge.u32 %p1, %r2, %r1;
    @%p1 bra FINISH;

    mad.wide.u32 %rd3, %r2, 4, %rd1;
    ld.global.f32 %f1, [%rd3];

    setp.eq.f32 %p2, %f1, 0f00000000;
    @%p2 add.u32 %r7, %r7, 1;
    fma.rn.f32 %f2, %f1, %f1, %f2;

    add.u32 %r2, %r2, %r5;
    bra LOOP;

FINISH:
    setp.eq.u32 %p3, %r7, 0;
    @%p3 bra NO_ZEROS;
    atom.global.add.u32 %r8, [%rd2], %r7;
NO_ZEROS:
    setp.eq.f32 %p4, %f2, 0f00000000;
    @%p4 bra DONE;
    add.u64 %rd4, %rd2, 4;
    atom.global.add.f32 %f3, [%rd4], %f2;
DONE:
    ret;
}
"
}

/// Exact zero count and sum of squares of a CUDA tensor, reduced where it
/// lives: one small kernel, one synchronous copy of sixteen bytes. The copy
/// is synchronous without apology — this runs at the step boundary, which is
/// a synchronization point already, over the few tensors the statistical
/// sentinels read (ADR 0018 slice 7). Sum of squares in f32: the values are
/// bounded probabilities or zeros, and the threshold is a documented
/// heuristic, not a bit-exact comparison.
pub(crate) fn zeros_sumsq_cuda(tensor: &Rc<Tensor>) -> Result<(usize, f64)> {
    let Storage::Cuda(buf) = &tensor.storage else {
        return err("zeros_sumsq_cuda on a CPU tensor — dispatch bug");
    };
    let len = tensor.len();
    if len == 0 {
        return Ok((0, 0.0));
    }
    fits_u32(len, "statistics input length")?;
    let device = buf.device();
    let out = alloc_f32(&device, 4)?;
    out.copy_from_host(&[0u8; 16])
        .map_err(|e| crate::TensorError(format!("CUDA statistics zeroing failed — {e}")))?;
    let name = "stats_reduce";
    let device_key = device.ordinal() as u64;
    let cache_key = (device_key, name.to_string(), 0);
    let cached = MODULES.with(|m| m.borrow().get(&cache_key).cloned());
    let module = match cached {
        Some(m) => m,
        None => {
            let module = Rc::new(device.load_ptx(stats_ptx()).map_err(|e| {
                crate::TensorError(format!("statistics PTX rejected — engine bug: {e}"))
            })?);
            MODULES.with(|m| m.borrow_mut().insert(cache_key, module.clone()));
            module
        }
    };
    let kernel = module
        .kernel(name)
        .map_err(|e| crate::TensorError(format!("kernel {name} missing — engine bug: {e}")))?;
    let grid = (len.div_ceil(128).min(64) as u32).max(1);
    kernel
        .launch(
            grid,
            128,
            &[
                KernelArg::U64(buf.device_ptr()),
                KernelArg::U64(out.device_ptr()),
                KernelArg::U32(len as u32),
            ],
        )
        .map_err(|e| crate::TensorError(format!("CUDA statistics launch failed — {e}")))?;
    let host = out
        .copy_to_host()
        .map_err(|e| crate::TensorError(format!("CUDA statistics readback failed — {e}")))?;
    let zeros = u32::from_le_bytes([host[0], host[1], host[2], host[3]]);
    let sumsq = f32::from_le_bytes([host[4], host[5], host[6], host[7]]);
    Ok((zeros as usize, sumsq as f64))
}

pub(crate) fn softmax_cuda(x: &Rc<Tensor>, over: &str) -> Result<Rc<Tensor>> {
    let Storage::Cuda(in_buf) = &x.storage else {
        return err("softmax_cuda on a CPU tensor — dispatch bug");
    };
    let Some(pos) = x.axis_index(over) else {
        return err(format!(
            "cannot softmax over `{over}` — this tensor has no such axis"
        ));
    };
    let size = x.axes[pos].size;
    let inner: usize = x.axes[pos + 1..].iter().map(|a| a.size).product();
    let outer: usize = x.axes[..pos].iter().map(|a| a.size).product();
    let cells = outer * inner.max(1);
    let len = x.len();
    fits_u32(len, "softmax input length")?;
    let device = in_buf.device();
    let out_buf = alloc_f32(&device, len)?;
    if cells > 0 && size > 0 {
        let name = "softmax_f32";
        let device_key = device.ordinal() as u64;
        let cache_key = (device_key, name.to_string(), 0);
        let cached = MODULES.with(|m| m.borrow().get(&cache_key).cloned());
        let module = match cached {
            Some(m) => m,
            None => {
                let module = Rc::new(device.load_ptx(softmax_ptx()).map_err(|e| {
                    crate::TensorError(format!("softmax PTX rejected — engine bug: {e}"))
                })?);
                MODULES.with(|m| m.borrow_mut().insert(cache_key, module.clone()));
                module
            }
        };
        let kernel = module
            .kernel(name)
            .map_err(|e| crate::TensorError(format!("kernel {name} missing — engine bug: {e}")))?;
        kernel
            .launch(
                (cells as u32).div_ceil(128),
                128,
                &[
                    KernelArg::U64(out_buf.device_ptr()),
                    KernelArg::U64(in_buf.device_ptr()),
                    KernelArg::U32(cells as u32),
                    KernelArg::U32(size as u32),
                    KernelArg::U32(inner as u32),
                ],
            )
            .map_err(|e| crate::TensorError(format!("CUDA softmax launch failed — {e}")))?;
    }
    produced_cuda(
        Op::Softmax {
            over: over.to_string(),
        },
        vec![x.clone()],
        x.axes.clone(),
        out_buf,
        crate::CudaScan::Scan,
    )
}

/// Split one axis into several on a CUDA tensor — the purest operation in the
/// engine: data never moves, so the device path is the CPU path verbatim.
/// The output shares the input's allocation (immutable by construction) and
/// only the axes change. Bit-exact in the strongest sense: identical bytes,
/// not copied bytes.
pub(crate) fn split_axis_cuda(x: &Rc<Tensor>, into: Vec<Axis>, pos: usize) -> Result<Rc<Tensor>> {
    let Storage::Cuda(buf) = &x.storage else {
        return err("split_axis_cuda on a CPU tensor — dispatch bug");
    };
    let mut axes: Vec<Axis> = x.axes[..pos].to_vec();
    axes.extend(into.iter().cloned());
    axes.extend(x.axes[pos + 1..].iter().cloned());
    // The node keeps the operation in the autodiff graph while the storage
    // is shared — backward sees the split, memory never moves.
    Ok(crate::Tensor::raw_cuda_shared(
        Op::Split {
            axis: x.axes[pos].name.clone(),
            into,
        },
        vec![x.clone()],
        axes,
        buf.clone(),
    ))
}

/// A generalized strided-copy kernel, monomorphized per rank, on the exact
/// decomposition pattern of the proven elementwise walk: the output flat
/// index is decomposed in reverse axis order, each coordinate shifted by its
/// per-axis offset and accumulated with input strides. Narrow is the
/// motivating case — offset nonzero on exactly one axis — written against the
/// general machine honestly rather than special-cased. Bit-exact trivially:
/// a copy is a copy.
fn copy_ptx(name: &str, rank: usize) -> String {
    let mut params = String::new();
    for pos in 0..rank {
        params.push_str(&format!(
            "    .param .u32 {name}_osz{pos},\n    .param .u32 {name}_ist{pos},\n    .param .u32 {name}_off{pos},\n"
        ));
    }
    if !params.is_empty() {
        params.pop();
        params.pop();
        params.push('\n');
    }
    let trailing_comma = if rank > 0 { "," } else { "" };

    let mut walk = String::new();
    for pos in (0..rank).rev() {
        walk.push_str(&format!(
            "    ld.param.u32 %r8, [{name}_osz{pos}];\n\
            \x20   ld.param.u32 %r9, [{name}_ist{pos}];\n\
            \x20   ld.param.u32 %r10, [{name}_off{pos}];\n\
            \x20   rem.u32 %r11, %r5, %r8;\n\
            \x20   div.u32 %r5, %r5, %r8;\n\
            \x20   add.u32 %r11, %r11, %r10;\n\
            \x20   mad.lo.u32 %r6, %r11, %r9, %r6;\n"
        ));
    }

    format!(
        r".version 8.0
.target sm_75
.address_size 64

.visible .entry {name}(
    .param .u64 {name}_out,
    .param .u64 {name}_in,
    .param .u32 {name}_n{trailing_comma}
{params})
{{
    .reg .u32 %r<12>;
    .reg .u64 %rd<6>;
    .reg .f32 %f<3>;
    .reg .pred %p<3>;

    ld.param.u64 %rd1, [{name}_out];
    ld.param.u64 %rd2, [{name}_in];
    ld.param.u32 %r1, [{name}_n];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r2, %r2, %r3, %r4;

    setp.ge.u32 %p1, %r2, %r1;
    @%p1 bra DONE;

    mov.u32 %r5, %r2;
    mov.u32 %r6, 0;
{walk}
    mad.wide.u32 %rd4, %r6, 4, %rd2;
    ld.global.f32 %f1, [%rd4];
    mad.wide.u32 %rd5, %r2, 4, %rd1;
    st.global.f32 [%rd5], %f1;

DONE:
    ret;
}}
"
    )
}

/// Launch the strided-copy machine: one output allocation, the monomorphized
/// kernel for the rank, per-axis (output size, input stride, offset) triples
/// marshalled in order. Shared by every op whose truth is "the same bytes,
/// rearranged by coordinate arithmetic".
fn launch_copy(
    x: &Rc<Tensor>,
    in_buf: &galva_cuda::CudaBuffer,
    out_axes: &[Axis],
    offsets: &[usize],
) -> Result<galva_cuda::CudaBuffer> {
    let rank = out_axes.len();
    if rank > MAX_RANK {
        return err(format!(
            "copy kernels decompose up to rank {MAX_RANK} — this is rank {rank}, reported rather than truncated"
        ));
    }
    let out_len: usize = out_axes.iter().map(|a| a.size).product::<usize>().max(1);
    fits_u32(out_len, "copy output length")?;
    let in_strides = strides_of(&x.axes);
    let device = in_buf.device();
    let out_buf = alloc_f32(&device, out_len)?;
    if out_len > 0 && !x.is_empty() {
        let name = format!("copy_r{rank}");
        let device_key = device.ordinal() as u64;
        let cache_key = (device_key, "copy".to_string(), rank);
        let cached = MODULES.with(|m| m.borrow().get(&cache_key).cloned());
        let module = match cached {
            Some(m) => m,
            None => {
                let module = Rc::new(device.load_ptx(&copy_ptx(&name, rank)).map_err(|e| {
                    crate::TensorError(format!("generated copy PTX rejected — engine bug: {e}"))
                })?);
                MODULES.with(|m| m.borrow_mut().insert(cache_key, module.clone()));
                module
            }
        };
        let kernel = module
            .kernel(&name)
            .map_err(|e| crate::TensorError(format!("kernel {name} missing — engine bug: {e}")))?;
        let mut args = vec![
            KernelArg::U64(out_buf.device_ptr()),
            KernelArg::U64(in_buf.device_ptr()),
            KernelArg::U32(out_len as u32),
        ];
        for pos in 0..rank {
            args.push(KernelArg::U32(out_axes[pos].size as u32));
            args.push(KernelArg::U32(in_strides[pos] as u32));
            args.push(KernelArg::U32(offsets[pos] as u32));
        }
        kernel
            .launch((out_len as u32).div_ceil(128), 128, &args)
            .map_err(|e| crate::TensorError(format!("CUDA copy launch failed — {e}")))?;
    }
    Ok(out_buf)
}

/// Contiguous strides of a dense row-major layout — the input-side truth the
/// copy machine walks against.
fn strides_of(axes: &[Axis]) -> Vec<usize> {
    let mut strides = vec![1usize; axes.len()];
    for pos in (0..axes.len().saturating_sub(1)).rev() {
        strides[pos] = strides[pos + 1] * axes[pos + 1].size;
    }
    strides
}

/// Narrow on device — consecutive entries along one axis, carved by the copy
/// machine with the offset on exactly that axis.
pub(crate) fn narrow_cuda(
    x: &Rc<Tensor>,
    pos: usize,
    start: usize,
    len: usize,
) -> Result<Rc<Tensor>> {
    let Storage::Cuda(in_buf) = &x.storage else {
        return err("narrow_cuda on a CPU tensor — dispatch bug");
    };
    let out_axes: Vec<Axis> = x
        .axes
        .iter()
        .enumerate()
        .map(|(i, a)| {
            if i == pos {
                Axis::new(&a.name, len)
            } else {
                a.clone()
            }
        })
        .collect();
    let mut offsets = vec![0usize; x.axes.len()];
    offsets[pos] = start;
    let out_buf = launch_copy(x, in_buf, &out_axes, &offsets)?;
    produced_cuda(
        Op::Narrow {
            over: x.axes[pos].name.clone(),
            start,
            len,
        },
        vec![x.clone()],
        out_axes,
        out_buf,
        crate::CudaScan::Scan,
    )
}

/// Gather rows by integer indices — embedding lookup, the heartbeat of every
/// transformer step. One kernel for every rank: because row-major layout is
/// contiguous, the output flat index decomposes into exactly three logical
/// blocks (outer × indices × inner) no matter how many axes each block
/// gathers. Indices are control-plane data: validated on the host in the
/// op's own words — integrality and bounds, exactly as the CPU path — then
/// the kernel reads them from device memory. Bit-exact trivially: a copy
/// through indirection is still a copy.
fn gather_rows_ptx() -> &'static str {
    r"
.version 8.0
.target sm_75
.address_size 64

.visible .entry gather_rows(
    .param .u64 gather_rows_out,
    .param .u64 gather_rows_x,
    .param .u64 gather_rows_idx,
    .param .u32 gather_rows_len,
    .param .u32 gather_rows_size,
    .param .u32 gather_rows_inner,
    .param .u32 gather_rows_jcount
)
{
    .reg .u32 %r<16>;
    .reg .u64 %rd<7>;
    .reg .f32 %f<3>;
    .reg .pred %p<3>;

    ld.param.u64 %rd1, [gather_rows_out];
    ld.param.u64 %rd2, [gather_rows_x];
    ld.param.u64 %rd3, [gather_rows_idx];
    ld.param.u32 %r1, [gather_rows_len];
    ld.param.u32 %r2, [gather_rows_size];
    ld.param.u32 %r3, [gather_rows_inner];
    ld.param.u32 %r4, [gather_rows_jcount];

    mov.u32 %r5, %ctaid.x;
    mov.u32 %r6, %ntid.x;
    mov.u32 %r7, %tid.x;
    mad.lo.u32 %r5, %r5, %r6, %r7;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra DONE;

    // three-block decomposition: o, then j, then i within inner.
    mad.lo.u32 %r8, %r4, %r3, 0;
    div.u32 %r9, %r5, %r8;
    rem.u32 %r10, %r5, %r8;
    div.u32 %r11, %r10, %r3;
    rem.u32 %r12, %r10, %r3;

    // idx value from the indices buffer, exactly integral by host validation.
    mad.wide.u32 %rd4, %r11, 4, %rd3;
    ld.global.f32 %f1, [%rd4];
    cvt.rzi.u32.f32 %r13, %f1;

    // src = (o * size + idx) * inner + i
    mad.lo.u32 %r14, %r9, %r2, %r13;
    mad.lo.u32 %r14, %r14, %r3, %r12;
    mad.wide.u32 %rd5, %r14, 4, %rd2;
    ld.global.f32 %f2, [%rd5];
    mad.wide.u32 %rd6, %r5, 4, %rd1;
    st.global.f32 [%rd6], %f2;

DONE:
    ret;
}
"
}

/// Gather on device. Validation policy, stated plainly because it is a design
/// decision: indices are validated on the host in the operation's own words
/// before any launch — a device-resident index tensor is read back for the
/// check, a small control-plane transfer written here rather than hidden.
pub(crate) fn gather_cuda(x: &Rc<Tensor>, indices: &Rc<Tensor>, pos: usize) -> Result<Rc<Tensor>> {
    let Storage::Cuda(x_buf) = &x.storage else {
        return err("gather_cuda on a CPU tensor — dispatch bug");
    };
    let size = x.axes[pos].size;
    let idx_host: Vec<f32> = if indices.on_cuda() {
        indices.host_copy()?
    } else {
        indices.cpu().to_vec()
    };
    for (j, &idx) in idx_host.iter().enumerate() {
        if idx < 0.0 || idx as usize >= size || idx.fract() != 0.0 {
            return err(format!(
                "gather index {} at position {} is outside `{}` of size {}",
                idx, j, x.axes[pos].name, size
            ));
        }
    }
    let inner: usize = x.axes[pos + 1..].iter().map(|a| a.size).product();
    let outer: usize = x.axes[..pos].iter().map(|a| a.size).product();
    let jcount = indices.len();
    let out_len = outer * jcount * inner;
    fits_u32(out_len, "gather output length")?;
    let device = x_buf.device();
    // Indices travel to the device if they are not there — control-plane
    // upload, part of the operation, documented here.
    let idx_bytes: Vec<u8> = idx_host.iter().flat_map(|f| f.to_le_bytes()).collect();
    let idx_buf = alloc_f32(&device, jcount)?;
    idx_buf
        .copy_from_host(&idx_bytes)
        .map_err(|e| crate::TensorError(format!("uploading gather indices failed — {e}")))?;
    let out_buf = alloc_f32(&device, out_len)?;
    if out_len > 0 {
        let name = "gather_rows";
        let device_key = device.ordinal() as u64;
        let cache_key = (device_key, name.to_string(), 0);
        let cached = MODULES.with(|m| m.borrow().get(&cache_key).cloned());
        let module = match cached {
            Some(m) => m,
            None => {
                let module = Rc::new(device.load_ptx(gather_rows_ptx()).map_err(|e| {
                    crate::TensorError(format!("gather PTX rejected — engine bug: {e}"))
                })?);
                MODULES.with(|m| m.borrow_mut().insert(cache_key, module.clone()));
                module
            }
        };
        let kernel = module
            .kernel(name)
            .map_err(|e| crate::TensorError(format!("kernel {name} missing — engine bug: {e}")))?;
        kernel
            .launch(
                (out_len as u32).div_ceil(128),
                128,
                &[
                    KernelArg::U64(out_buf.device_ptr()),
                    KernelArg::U64(x_buf.device_ptr()),
                    KernelArg::U64(idx_buf.device_ptr()),
                    KernelArg::U32(out_len as u32),
                    KernelArg::U32(size as u32),
                    KernelArg::U32(inner as u32),
                    KernelArg::U32(jcount as u32),
                ],
            )
            .map_err(|e| crate::TensorError(format!("CUDA gather launch failed — {e}")))?;
    }
    let mut axes: Vec<Axis> = x.axes[..pos].to_vec();
    axes.extend(indices.axes.iter().cloned());
    axes.extend(x.axes[pos + 1..].iter().cloned());
    produced_cuda(
        Op::Gather {
            over: x.axes[pos].name.clone(),
        },
        vec![x.clone(), indices.clone()],
        axes,
        out_buf,
        crate::CudaScan::Scan,
    )
}

/// Argmax along one axis — one thread per fiber, the CPU's exact scan order.
/// No arithmetic at all: comparisons and indices, so parity is not even a
/// numerical question — bit-exact by construction, ties broken exactly as the
/// CPU breaks them (strictly-greater keeps the first).
fn argmax_ptx() -> &'static str {
    r"
.version 8.0
.target sm_75
.address_size 64

.visible .entry argmax_f32(
    .param .u64 argmax_f32_out,
    .param .u64 argmax_f32_in,
    .param .u32 argmax_f32_cells,
    .param .u32 argmax_f32_size,
    .param .u32 argmax_f32_inner
)
{
    .reg .u32 %r<16>;
    .reg .u64 %rd<6>;
    .reg .f32 %f<4>;
    .reg .pred %p<4>;

    ld.param.u64 %rd1, [argmax_f32_out];
    ld.param.u64 %rd2, [argmax_f32_in];
    ld.param.u32 %r1, [argmax_f32_cells];
    ld.param.u32 %r2, [argmax_f32_size];
    ld.param.u32 %r3, [argmax_f32_inner];

    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ntid.x;
    mov.u32 %r6, %tid.x;
    mad.lo.u32 %r4, %r4, %r5, %r6;
    setp.ge.u32 %p1, %r4, %r1;
    @%p1 bra DONE;

    div.u32 %r7, %r4, %r3;
    rem.u32 %r8, %r4, %r3;
    mad.lo.u32 %r9, %r7, %r2, 0;
    mad.lo.u32 %r9, %r9, %r3, %r8;

    mov.u32 %r10, 0;
    mov.u32 %r11, 0;
    mov.f32 %f1, 0fFF800000;
SCAN:
    setp.ge.u32 %p2, %r10, %r2;
    @%p2 bra WRITE;
    mad.lo.u32 %r12, %r10, %r3, %r9;
    mad.wide.u32 %rd3, %r12, 4, %rd2;
    ld.global.f32 %f2, [%rd3];
    setp.gt.f32 %p3, %f2, %f1;
    @!%p3 bra NEXT;
    mov.f32 %f1, %f2;
    mov.u32 %r11, %r10;
NEXT:
    add.u32 %r10, %r10, 1;
    bra SCAN;

WRITE:
    cvt.rn.f32.u32 %f3, %r11;
    mad.wide.u32 %rd4, %r4, 4, %rd1;
    st.global.f32 [%rd4], %f3;

DONE:
    ret;
}
"
}

/// Argmax on device — fiber decomposition mirrors the CPU cell-for-cell.
pub(crate) fn argmax_cuda(x: &Rc<Tensor>, pos: usize) -> Result<Rc<Tensor>> {
    let Storage::Cuda(in_buf) = &x.storage else {
        return err("argmax_cuda on a CPU tensor — dispatch bug");
    };
    let size = x.axes[pos].size;
    let inner: usize = x.axes[pos + 1..].iter().map(|a| a.size).product();
    let outer: usize = x.axes[..pos].iter().map(|a| a.size).product();
    let cells = outer * inner.max(1);
    let device = in_buf.device();
    let out_buf = alloc_f32(&device, cells)?;
    if cells > 0 && size > 0 {
        let name = "argmax_f32";
        let device_key = device.ordinal() as u64;
        let cache_key = (device_key, name.to_string(), 0);
        let cached = MODULES.with(|m| m.borrow().get(&cache_key).cloned());
        let module = match cached {
            Some(m) => m,
            None => {
                let module = Rc::new(device.load_ptx(argmax_ptx()).map_err(|e| {
                    crate::TensorError(format!("argmax PTX rejected — engine bug: {e}"))
                })?);
                MODULES.with(|m| m.borrow_mut().insert(cache_key, module.clone()));
                module
            }
        };
        let kernel = module
            .kernel(name)
            .map_err(|e| crate::TensorError(format!("kernel {name} missing — engine bug: {e}")))?;
        kernel
            .launch(
                (cells as u32).div_ceil(128),
                128,
                &[
                    KernelArg::U64(out_buf.device_ptr()),
                    KernelArg::U64(in_buf.device_ptr()),
                    KernelArg::U32(cells as u32),
                    KernelArg::U32(size as u32),
                    KernelArg::U32(inner as u32),
                ],
            )
            .map_err(|e| crate::TensorError(format!("CUDA argmax launch failed — {e}")))?;
    }
    let axes: Vec<Axis> = x
        .axes
        .iter()
        .filter(|a| a.name != x.axes[pos].name)
        .cloned()
        .collect();
    produced_cuda(
        Op::Argmax {
            over: x.axes[pos].name.clone(),
        },
        vec![x.clone()],
        axes,
        out_buf,
        crate::CudaScan::Scan,
    )
}

/// Fused softmax cross-entropy, first stage: one thread per non-class cell
/// computes that cell's loss contribution — the CPU's exact three-step logic
/// (max, sum of exponentials, target correction). The transcendentals ride
/// the hardware units — tolerance-documented, measured in the tests.
fn ce_cells_ptx() -> &'static str {
    r"
.version 8.0
.target sm_75
.address_size 64

.visible .entry ce_cells(
    .param .u64 ce_cells_out,
    .param .u64 ce_cells_logits,
    .param .u64 ce_cells_targets,
    .param .u32 ce_cells_cells,
    .param .u32 ce_cells_size,
    .param .u32 ce_cells_inner
)
{
    .reg .u32 %r<16>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<12>;
    .reg .pred %p<4>;

    ld.param.u64 %rd1, [ce_cells_out];
    ld.param.u64 %rd2, [ce_cells_logits];
    ld.param.u64 %rd3, [ce_cells_targets];
    ld.param.u32 %r1, [ce_cells_cells];
    ld.param.u32 %r2, [ce_cells_size];
    ld.param.u32 %r3, [ce_cells_inner];

    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ntid.x;
    mov.u32 %r6, %tid.x;
    mad.lo.u32 %r4, %r4, %r5, %r6;
    setp.ge.u32 %p1, %r4, %r1;
    @%p1 bra DONE;

    // cell decomposition exactly like the CPU: base = o*size*inner + i.
    div.u32 %r7, %r4, %r3;
    rem.u32 %r8, %r4, %r3;
    mad.lo.u32 %r9, %r7, %r2, 0;
    mad.lo.u32 %r9, %r9, %r3, %r8;

    // pass 1 - max along the class axis.
    mov.u32 %r10, 0;
    mov.f32 %f1, 0fFF800000;
CEMAX:
    setp.ge.u32 %p2, %r10, %r2;
    @%p2 bra CEEXPPRE;
    mad.lo.u32 %r11, %r10, %r3, %r9;
    mad.wide.u32 %rd4, %r11, 4, %rd2;
    ld.global.f32 %f2, [%rd4];
    max.f32 %f1, %f1, %f2;
    add.u32 %r10, %r10, 1;
    bra CEMAX;

CEEXPPRE:
    // pass 2 - sum of exp(x - max), in scan order.
    mov.u32 %r10, 0;
    mov.f32 %f3, 0f00000000;
CEEXP:
    setp.ge.u32 %p2, %r10, %r2;
    @%p2 bra CETARGET;
    mad.lo.u32 %r11, %r10, %r3, %r9;
    mad.wide.u32 %rd4, %r11, 4, %rd2;
    ld.global.f32 %f2, [%rd4];
    sub.rn.f32 %f4, %f2, %f1;
    mul.rn.f32 %f4, %f4, 0f3FB8AA3B;
    ex2.approx.f32 %f4, %f4;
    add.rn.f32 %f3, %f3, %f4;
    add.u32 %r10, %r10, 1;
    bra CEEXP;

CETARGET:
    // the cell's target logit: index from the targets buffer.
    mad.wide.u32 %rd5, %r4, 4, %rd3;
    ld.global.f32 %f5, [%rd5];
    cvt.rzi.u32.f32 %r12, %f5;
    mad.lo.u32 %r11, %r12, %r3, %r9;
    mad.wide.u32 %rd6, %r11, 4, %rd2;
    ld.global.f32 %f6, [%rd6];

    // loss = -(target - max) + ln(sum_exp); ln through lg2 like the unary core.
    sub.rn.f32 %f7, %f6, %f1;
    neg.f32 %f7, %f7;
    lg2.approx.f32 %f8, %f3;
    mul.rn.f32 %f8, %f8, 0f3F317218;
    add.rn.f32 %f7, %f7, %f8;
    mad.wide.u32 %rd7, %r4, 4, %rd1;
    st.global.f32 [%rd7], %f7;

DONE:
    ret;
}
"
}

/// Cross-entropy on device — cells in parallel, then the reduction the CPU
/// performs serially, composed through the proven bit-exact reduction path:
/// the sum walks the cells in the CPU's own order, the division comes after,
/// so the only divergence is inside the transcendentals of each cell.
pub(crate) fn cross_entropy_cuda(
    logits: &Rc<Tensor>,
    targets: &Rc<Tensor>,
    pos: usize,
) -> Result<Rc<Tensor>> {
    let Storage::Cuda(l_buf) = &logits.storage else {
        return err("cross_entropy_cuda on CPU logits — dispatch bug");
    };
    let size = logits.axes[pos].size;
    let inner: usize = logits.axes[pos + 1..].iter().map(|a| a.size).product();
    let outer: usize = logits.axes[..pos].iter().map(|a| a.size).product();
    let cells = outer * inner.max(1);
    // Target validation is the op's contract — host-side, in the op's words,
    // exactly as gather validates its indices.
    let t_host: Vec<f32> = if targets.on_cuda() {
        targets.host_copy()?
    } else {
        targets.cpu().to_vec()
    };
    // The check mirrors the oracle exactly: the cast is Rust's saturating
    // float-to-int, the comparison is against the class count — no more, no
    // less. Stricter would be a divergence, and parity is the law here.
    for &t in &t_host {
        let target = t as usize;
        if target >= size {
            return err(format!(
                "target class {target} does not exist — the `{}` axis has {size} classes",
                logits.axes[pos].name
            ));
        }
    }
    let device = l_buf.device();
    let t_bytes: Vec<u8> = t_host.iter().flat_map(|f| f.to_le_bytes()).collect();
    let t_buf = alloc_f32(&device, cells)?;
    t_buf
        .copy_from_host(&t_bytes)
        .map_err(|e| crate::TensorError(format!("uploading targets failed — {e}")))?;
    let cells_buf = alloc_f32(&device, cells)?;
    if cells > 0 {
        let name = "ce_cells";
        let device_key = device.ordinal() as u64;
        let cache_key = (device_key, name.to_string(), 0);
        let cached = MODULES.with(|m| m.borrow().get(&cache_key).cloned());
        let module = match cached {
            Some(m) => m,
            None => {
                let module = Rc::new(device.load_ptx(ce_cells_ptx()).map_err(|e| {
                    crate::TensorError(format!("cross-entropy PTX rejected — engine bug: {e}"))
                })?);
                MODULES.with(|m| m.borrow_mut().insert(cache_key, module.clone()));
                module
            }
        };
        let kernel = module
            .kernel(name)
            .map_err(|e| crate::TensorError(format!("kernel {name} missing — engine bug: {e}")))?;
        kernel
            .launch(
                (cells as u32).div_ceil(128),
                128,
                &[
                    KernelArg::U64(cells_buf.device_ptr()),
                    KernelArg::U64(l_buf.device_ptr()),
                    KernelArg::U64(t_buf.device_ptr()),
                    KernelArg::U32(cells as u32),
                    KernelArg::U32(size as u32),
                    KernelArg::U32(inner as u32),
                ],
            )
            .map_err(|e| crate::TensorError(format!("CUDA cross-entropy launch failed — {e}")))?;
    }
    // Mean over every cell — the reduction is the proven bit-exact one, so
    // composition never adds a numerical question of its own. Ownership is
    // plain: the cells buffer moves into its tensor, the reduced scalar's
    // allocation is shared into the final tensor, and the intermediates drop
    // without a soundness question anywhere. The final tensor carries the
    // operation's node exactly as the CPU path produces it — backward sees
    // one fused cross-entropy, never the composition.
    let cells_t = Tensor::raw_cuda(vec![Axis::new("cells", cells.max(1))], cells_buf);
    let over: Vec<String> = vec!["cells".to_string()];
    let meaned = reduce_cuda(&cells_t, &over, true, Op::Sum { over: over.clone() })?;
    let Storage::Cuda(mean_buf) = &meaned.storage else {
        return err("reduce_cuda returned a CPU tensor — engine bug");
    };
    let _ = meaned;
    Ok(Tensor::raw_cuda_shared(
        Op::CrossEntropy {
            classes: logits.axes[pos].name.clone(),
        },
        vec![logits.clone(), targets.clone()],
        Vec::new(),
        mean_buf.clone(),
    ))
}

/// Concatenation along one axis — one kernel for every rank, on the same
/// three-block insight as gather: outer blocks copy contiguously, so the flat
/// index decomposes into (outer, concat-position, inner) whatever the true
/// rank. The position selects its side by comparison; everything else is a
/// copy. Bit-exact trivially.
fn concat_ptx() -> &'static str {
    r"
.version 8.0
.target sm_75
.address_size 64

.visible .entry concat_f32(
    .param .u64 concat_f32_out,
    .param .u64 concat_f32_x,
    .param .u64 concat_f32_y,
    .param .u32 concat_f32_len,
    .param .u32 concat_f32_xs,
    .param .u32 concat_f32_ys,
    .param .u32 concat_f32_inner
)
{
    .reg .u32 %r<20>;
    .reg .u64 %rd<7>;
    .reg .f32 %f<3>;
    .reg .pred %p<4>;

    ld.param.u64 %rd1, [concat_f32_out];
    ld.param.u64 %rd2, [concat_f32_x];
    ld.param.u64 %rd3, [concat_f32_y];
    ld.param.u32 %r1, [concat_f32_len];
    ld.param.u32 %r2, [concat_f32_xs];
    ld.param.u32 %r3, [concat_f32_ys];
    ld.param.u32 %r4, [concat_f32_inner];

    mov.u32 %r5, %ctaid.x;
    mov.u32 %r6, %ntid.x;
    mov.u32 %r7, %tid.x;
    mad.lo.u32 %r5, %r5, %r6, %r7;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra DONE;

    // total concat width and the three-block decomposition.
    add.u32 %r8, %r2, %r3;
    mad.lo.u32 %r9, %r8, %r4, 0;
    div.u32 %r10, %r5, %r9;
    rem.u32 %r11, %r5, %r9;
    div.u32 %r12, %r11, %r4;
    rem.u32 %r13, %r11, %r4;

    // select the side by position, compute the source index within it.
    setp.lt.u32 %p2, %r12, %r2;
    @%p2 bra LEFT;
    // right side: c2 = c - xs; src = (o*ys + c2)*inner + i
    sub.u32 %r14, %r12, %r2;
    mad.lo.u32 %r15, %r10, %r3, %r14;
    mad.lo.u32 %r15, %r15, %r4, %r13;
    mad.wide.u32 %rd4, %r15, 4, %rd3;
    ld.global.f32 %f1, [%rd4];
    bra STORE;
LEFT:
    // left side: src = (o*xs + c)*inner + i
    mad.lo.u32 %r15, %r10, %r2, %r12;
    mad.lo.u32 %r15, %r15, %r4, %r13;
    mad.wide.u32 %rd4, %r15, 4, %rd2;
    ld.global.f32 %f1, [%rd4];
STORE:
    mad.wide.u32 %rd5, %r5, 4, %rd1;
    st.global.f32 [%rd5], %f1;

DONE:
    ret;
}
"
}

/// Concat on device — both operands CUDA-resident or the op refuses in the
/// dispatch's own words upstream; the copy itself is arithmetic-free.
pub(crate) fn concat_cuda(
    x: &Rc<Tensor>,
    y: &Rc<Tensor>,
    xo: usize,
    over: &str,
) -> Result<Rc<Tensor>> {
    let (Storage::Cuda(x_buf), Storage::Cuda(y_buf)) = (&x.storage, &y.storage) else {
        return err(
            "concat mixes a CUDA tensor with a CPU tensor — device placement is explicit;              move the other side with `device` first",
        );
    };
    let xs = x.axes[xo].size;
    let ys = y.axes[xo].size;
    let inner: usize = x.axes[xo + 1..].iter().map(|a| a.size).product();
    let outer: usize = x.axes[..xo].iter().map(|a| a.size).product();
    let out_len = outer * (xs + ys) * inner.max(1);
    fits_u32(out_len, "concat output length")?;
    let device = x_buf.device();
    let out_buf = alloc_f32(&device, out_len)?;
    if out_len > 0 {
        let name = "concat_f32";
        let device_key = device.ordinal() as u64;
        let cache_key = (device_key, name.to_string(), 0);
        let cached = MODULES.with(|m| m.borrow().get(&cache_key).cloned());
        let module = match cached {
            Some(m) => m,
            None => {
                let module = Rc::new(device.load_ptx(concat_ptx()).map_err(|e| {
                    crate::TensorError(format!("concat PTX rejected — engine bug: {e}"))
                })?);
                MODULES.with(|m| m.borrow_mut().insert(cache_key, module.clone()));
                module
            }
        };
        let kernel = module
            .kernel(name)
            .map_err(|e| crate::TensorError(format!("kernel {name} missing — engine bug: {e}")))?;
        let _ = y_buf;
        kernel
            .launch(
                (out_len as u32).div_ceil(128),
                128,
                &[
                    KernelArg::U64(out_buf.device_ptr()),
                    KernelArg::U64(x_buf.device_ptr()),
                    KernelArg::U64(y_buf.device_ptr()),
                    KernelArg::U32(out_len as u32),
                    KernelArg::U32(xs as u32),
                    KernelArg::U32(ys as u32),
                    KernelArg::U32(inner as u32),
                ],
            )
            .map_err(|e| crate::TensorError(format!("CUDA concat launch failed — {e}")))?;
    }
    let mut out_axes = x.axes.clone();
    out_axes[xo] = Axis::new(over, xs + ys);
    produced_cuda(
        Op::Concat {
            over: over.to_string(),
            left: xs,
        },
        vec![x.clone(), y.clone()],
        out_axes,
        out_buf,
        crate::CudaScan::Scan,
    )
}

/// The scalar core of each unary backward rule in PTX — reading `%f1` (input
/// value), `%f2` (output value), `%f3` (output gradient), writing `%f5`, with
/// `%f6`/`%f7` scratch. The arithmetic mirrors the CPU closures operation for
/// operation, in the same order: where the forward is exact IEEE the backward
/// is too, and the hardware transcendentals appear only where the rule itself
/// contains one.
fn unary_backward_core(op: &Op) -> Option<String> {
    Some(match op {
        Op::Neg => "neg.f32 %f5, %f3;".to_string(),
        Op::Exp => "mul.rn.f32 %f5, %f3, %f2;".to_string(),
        Op::Log => "div.rn.f32 %f5, %f3, %f1;".to_string(),
        Op::Sqrt => "mul.rn.f32 %f6, %f2, 0f40000000;\n    div.rn.f32 %f5, %f3, %f6;".to_string(),
        // sign(x)·g — subgradient 0 at exactly 0, as on the host.
        Op::Abs => concat!(
            "setp.gt.f32 %p2, %f1, 0f00000000;\n    selp.f32 %f6, 0f3F800000, 0f00000000, %p2;\n    ",
            "setp.lt.f32 %p2, %f1, 0f00000000;\n    selp.f32 %f6, 0fBF800000, %f6, %p2;\n    ",
            "mul.rn.f32 %f5, %f3, %f6;"
        )
        .to_string(),
        Op::Tanh => concat!(
            "mul.rn.f32 %f6, %f2, %f2;\n    sub.rn.f32 %f6, 0f3F800000, %f6;\n    ",
            "mul.rn.f32 %f5, %f3, %f6;"
        )
        .to_string(),
        Op::Sin => "cos.approx.f32 %f6, %f1;\n    mul.rn.f32 %f5, %f3, %f6;".to_string(),
        Op::Cos => "sin.approx.f32 %f6, %f1;\n    mul.rn.f32 %f6, %f3, %f6;\n    neg.f32 %f5, %f6;"
            .to_string(),
        Op::Relu => {
            "setp.gt.f32 %p2, %f1, 0f00000000;\n    selp.f32 %f5, %f3, 0f00000000, %p2;".to_string()
        }
        Op::Sigmoid => concat!(
            "sub.rn.f32 %f6, 0f3F800000, %f2;\n    mul.rn.f32 %f6, %f2, %f6;\n    ",
            "mul.rn.f32 %f5, %f3, %f6;"
        )
        .to_string(),
        Op::PowBase(base) => {
            let bits = format!("0f{:08X}", base.ln().to_bits());
            format!("mul.rn.f32 %f6, %f3, %f2;\n    mul.rn.f32 %f5, %f6, {bits};")
        }
        Op::PowConst(exponent) => {
            let e1 = format!("0f{:08X}", (exponent - 1.0).to_bits());
            let e = format!("0f{:08X}", exponent.to_bits());
            format!(
                "lg2.approx.f32 %f6, %f1;\n    mul.rn.f32 %f6, %f6, {e1};\n    ex2.approx.f32 %f6, %f6;\n    mul.rn.f32 %f6, %f6, {e};\n    mul.rn.f32 %f5, %f3, %f6;"
            )
        }
        _ => return None,
    })
}

/// Unary-backward kernels are flat ternary maps — input, output and gradient
/// tensors share one shape exactly, so one thread per element reads three
/// values, applies the rule, writes one. The same fusion structure as the
/// CPU's hand-written loops, generated instead of handwritten.
fn unary_backward_ptx(name: &str, core: &str) -> String {
    format!(
        r"
.version 8.0
.target sm_75
.address_size 64

.visible .entry {name}(
    .param .u64 {name}_out,
    .param .u64 {name}_x,
    .param .u64 {name}_y,
    .param .u64 {name}_g,
    .param .u32 {name}_len
)
{{
    .reg .u32 %r<8>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<8>;
    .reg .pred %p<3>;

    ld.param.u64 %rd1, [{name}_out];
    ld.param.u64 %rd2, [{name}_x];
    ld.param.u64 %rd3, [{name}_y];
    ld.param.u64 %rd4, [{name}_g];
    ld.param.u32 %r1, [{name}_len];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r2, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r2, %r1;
    @%p1 bra DONE;

    mad.wide.u32 %rd5, %r2, 4, %rd2;
    ld.global.f32 %f1, [%rd5];
    mad.wide.u32 %rd5, %r2, 4, %rd3;
    ld.global.f32 %f2, [%rd5];
    mad.wide.u32 %rd5, %r2, 4, %rd4;
    ld.global.f32 %f3, [%rd5];
    {core}
    mad.wide.u32 %rd5, %r2, 4, %rd1;
    st.global.f32 [%rd5], %f5;

DONE:
    ret;
}}
"
    )
}

/// The device twin of `fused_unary_backward` — same fusion structure, same
/// per-element arithmetic order, generated as one kernel per rule.
pub(crate) fn unary_backward_cuda(
    input: &Rc<Tensor>,
    output: &Rc<Tensor>,
    grad_out: &Rc<Tensor>,
    op: &Op,
) -> Result<Rc<Tensor>> {
    let (Storage::Cuda(x_buf), Storage::Cuda(y_buf), Storage::Cuda(g_buf)) =
        (&input.storage, &output.storage, &grad_out.storage)
    else {
        return err("unary_backward_cuda with CPU tensors — dispatch bug");
    };
    let len = input.len();
    let device = x_buf.device();
    let out_buf = alloc_f32(&device, len)?;
    if len > 0 {
        let key = format!("bun_{}", unary_op_key(op));
        let name = format!("bun_{}_k", unary_op_key(op));
        let device_key = device.ordinal() as u64;
        let cache_key = (device_key, key, 0);
        let cached = MODULES.with(|m| m.borrow().get(&cache_key).cloned());
        let module = match cached {
            Some(m) => m,
            None => {
                let core = unary_backward_core(op)
                    .expect("unary_backward_core covers every dispatched op — dispatch bug");
                let module = Rc::new(device.load_ptx(&unary_backward_ptx(&name, &core)).map_err(
                    |e| {
                        crate::TensorError(format!(
                            "backward PTX for {name} rejected — engine bug: {e}"
                        ))
                    },
                )?);
                MODULES.with(|m| m.borrow_mut().insert(cache_key, module.clone()));
                module
            }
        };
        let kernel = module
            .kernel(&name)
            .map_err(|e| crate::TensorError(format!("kernel {name} missing — engine bug: {e}")))?;
        kernel
            .launch(
                (len as u32).div_ceil(128),
                128,
                &[
                    KernelArg::U64(out_buf.device_ptr()),
                    KernelArg::U64(x_buf.device_ptr()),
                    KernelArg::U64(y_buf.device_ptr()),
                    KernelArg::U64(g_buf.device_ptr()),
                    KernelArg::U32(len as u32),
                ],
            )
            .map_err(|e| crate::TensorError(format!("CUDA backward launch failed — {e}")))?;
    }
    // Watch scans backward arithmetic exactly like forward arithmetic — the
    // raw construction here bypasses produced_cuda, so the scan is explicit:
    // the report names the forward operation whose rule produced the values,
    // on CPU and GPU alike (ADR 0018 slice 4).
    if crate::watch::enabled() {
        crate::cuda_scan::record(
            &out_buf,
            len,
            op.name(),
            &[input.clone(), output.clone(), grad_out.clone()],
        )?;
    }
    // Backward intermediates carry no node — the tape does not differentiate
    // itself. The buffer moves into the tensor; raw construction, exactly
    // like the CPU path's from_data.
    Ok(Tensor::raw_cuda(input.axes.clone(), out_buf))
}

/// A scalar of ones on the loss's device — backward's seed. One small honest
/// transfer at the tape's start: the value originates on the host because the
/// number 1.0 does, and pretending otherwise helps no one. Creation-op
/// placement policy in general is the next slice's question; this one exists
/// because backward cannot run at all without it.
pub(crate) fn ones_seed_cuda(loss: &Rc<Tensor>) -> Result<Rc<Tensor>> {
    let Storage::Cuda(buf) = &loss.storage else {
        return err("ones_seed_cuda on a CPU tensor — dispatch bug");
    };
    let len = loss.len();
    let device = buf.device();
    let out_buf = alloc_f32(&device, len)?;
    let ones: Vec<u8> = (0..len.max(1)).flat_map(|_| 1.0f32.to_le_bytes()).collect();
    out_buf
        .copy_from_host(&ones)
        .map_err(|e| crate::TensorError(format!("uploading backward seed failed — {e}")))?;
    Ok(Tensor::raw_cuda(loss.axes.clone(), out_buf))
}

/// Softmax backward — one thread per fiber, the CPU's exact two-pass scan:
/// dot accumulates in ascending order along the axis (the same sequence the
/// CPU fuses), then every element writes y*(g - dot). Pure exact IEEE
/// arithmetic given the inputs — divergence enters only through the forward
/// softmax's own documented tolerance, never here.
fn softmax_backward_ptx() -> &'static str {
    r"
.version 8.0
.target sm_75
.address_size 64

.visible .entry sm_bwd(
    .param .u64 sm_bwd_out,
    .param .u64 sm_bwd_y,
    .param .u64 sm_bwd_g,
    .param .u32 sm_bwd_cells,
    .param .u32 sm_bwd_size,
    .param .u32 sm_bwd_inner
)
{
    .reg .u32 %r<14>;
    .reg .u64 %rd<7>;
    .reg .f32 %f<8>;
    .reg .pred %p<4>;

    ld.param.u64 %rd1, [sm_bwd_out];
    ld.param.u64 %rd2, [sm_bwd_y];
    ld.param.u64 %rd3, [sm_bwd_g];
    ld.param.u32 %r1, [sm_bwd_cells];
    ld.param.u32 %r2, [sm_bwd_size];
    ld.param.u32 %r3, [sm_bwd_inner];

    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ntid.x;
    mov.u32 %r6, %tid.x;
    mad.lo.u32 %r4, %r4, %r5, %r6;
    setp.ge.u32 %p1, %r4, %r1;
    @%p1 bra DONE;

    div.u32 %r7, %r4, %r3;
    rem.u32 %r8, %r4, %r3;
    mad.lo.u32 %r9, %r7, %r2, 0;
    mad.lo.u32 %r9, %r9, %r3, %r8;

    // pass 1 - dot = sum(g*y) in ascending scan order.
    mov.u32 %r10, 0;
    mov.f32 %f1, 0f00000000;
DOTLOOP:
    setp.ge.u32 %p2, %r10, %r2;
    @%p2 bra WRITEPRE;
    mad.lo.u32 %r11, %r10, %r3, %r9;
    mad.wide.u32 %rd4, %r11, 4, %rd3;
    ld.global.f32 %f2, [%rd4];
    mad.wide.u32 %rd5, %r11, 4, %rd2;
    ld.global.f32 %f3, [%rd5];
    mul.rn.f32 %f4, %f2, %f3;
    add.rn.f32 %f1, %f1, %f4;
    add.u32 %r10, %r10, 1;
    bra DOTLOOP;

WRITEPRE:
    // pass 2 - write y*(g - dot) per element.
    mov.u32 %r10, 0;
WRITELOOP:
    setp.ge.u32 %p2, %r10, %r2;
    @%p2 bra DONE;
    mad.lo.u32 %r11, %r10, %r3, %r9;
    mad.wide.u32 %rd4, %r11, 4, %rd3;
    ld.global.f32 %f2, [%rd4];
    mad.wide.u32 %rd5, %r11, 4, %rd2;
    ld.global.f32 %f3, [%rd5];
    sub.rn.f32 %f4, %f2, %f1;
    mul.rn.f32 %f4, %f3, %f4;
    mad.wide.u32 %rd6, %r11, 4, %rd1;
    st.global.f32 [%rd6], %f4;
    add.u32 %r10, %r10, 1;
    bra WRITELOOP;

DONE:
    ret;
}
"
}

/// Softmax backward on device — fiber-for-fiber the CPU's scan.
pub(crate) fn softmax_backward_cuda(
    y: &Rc<Tensor>,
    grad_out: &Rc<Tensor>,
    pos: usize,
) -> Result<Rc<Tensor>> {
    let (Storage::Cuda(y_buf), Storage::Cuda(g_buf)) = (&y.storage, &grad_out.storage) else {
        return err("softmax_backward_cuda with CPU tensors — dispatch bug");
    };
    let size = y.axes[pos].size;
    let inner: usize = y.axes[pos + 1..].iter().map(|a| a.size).product();
    let outer: usize = y.axes[..pos].iter().map(|a| a.size).product();
    let cells = outer * inner.max(1);
    let len = y.len();
    let device = y_buf.device();
    let out_buf = alloc_f32(&device, len)?;
    if cells > 0 && size > 0 {
        let name = "sm_bwd";
        let device_key = device.ordinal() as u64;
        let cache_key = (device_key, name.to_string(), 0);
        let cached = MODULES.with(|m| m.borrow().get(&cache_key).cloned());
        let module = match cached {
            Some(m) => m,
            None => {
                let module = Rc::new(device.load_ptx(softmax_backward_ptx()).map_err(|e| {
                    crate::TensorError(format!("softmax-backward PTX rejected — engine bug: {e}"))
                })?);
                MODULES.with(|m| m.borrow_mut().insert(cache_key, module.clone()));
                module
            }
        };
        let kernel = module
            .kernel(name)
            .map_err(|e| crate::TensorError(format!("kernel {name} missing — engine bug: {e}")))?;
        kernel
            .launch(
                (cells as u32).div_ceil(128),
                128,
                &[
                    KernelArg::U64(out_buf.device_ptr()),
                    KernelArg::U64(y_buf.device_ptr()),
                    KernelArg::U64(g_buf.device_ptr()),
                    KernelArg::U32(cells as u32),
                    KernelArg::U32(size as u32),
                    KernelArg::U32(inner as u32),
                ],
            )
            .map_err(|e| {
                crate::TensorError(format!("CUDA softmax-backward launch failed — {e}"))
            })?;
    }
    if crate::watch::enabled() {
        crate::cuda_scan::record(&out_buf, y.len(), "softmax", &[y.clone(), grad_out.clone()])?;
    }
    Ok(Tensor::raw_cuda(y.axes.clone(), out_buf))
}

/// Cross-entropy backward on device — one thread per logit: subtract the
/// one-hot at the cell's target, scale by the mean-reduction factor. Exact
/// IEEE arithmetic; the only tolerance is the forward softmax's own.
pub(crate) fn cross_entropy_backward_cuda(
    logits: &Rc<Tensor>,
    targets_host: &[f32],
    probs: &Rc<Tensor>,
    scale: f32,
    pos: usize,
) -> Result<Rc<Tensor>> {
    let Storage::Cuda(p_buf) = &probs.storage else {
        return err("cross_entropy_backward_cuda with CPU probs — dispatch bug");
    };
    let size = logits.axes[pos].size;
    let inner: usize = logits.axes[pos + 1..].iter().map(|a| a.size).product();
    let len = logits.len();
    let cells = len / (size * inner).max(1) * inner.max(1);
    let _ = cells;
    let device = p_buf.device();
    let t_bytes: Vec<u8> = targets_host.iter().flat_map(|f| f.to_le_bytes()).collect();
    let t_buf = alloc_f32(&device, targets_host.len())?;
    t_buf
        .copy_from_host(&t_bytes)
        .map_err(|e| crate::TensorError(format!("uploading ce-backward targets failed — {e}")))?;
    let out_buf = alloc_f32(&device, len)?;
    if len > 0 {
        let name = "ce_bwd";
        let device_key = device.ordinal() as u64;
        let cache_key = (device_key, name.to_string(), 0);
        let cached = MODULES.with(|m| m.borrow().get(&cache_key).cloned());
        let module = match cached {
            Some(m) => m,
            None => {
                let module = Rc::new(device.load_ptx(ce_backward_ptx()).map_err(|e| {
                    crate::TensorError(format!("ce-backward PTX rejected — engine bug: {e}"))
                })?);
                MODULES.with(|m| m.borrow_mut().insert(cache_key, module.clone()));
                module
            }
        };
        let kernel = module
            .kernel(name)
            .map_err(|e| crate::TensorError(format!("kernel {name} missing — engine bug: {e}")))?;
        kernel
            .launch(
                (len as u32).div_ceil(128),
                128,
                &[
                    KernelArg::U64(out_buf.device_ptr()),
                    KernelArg::U64(p_buf.device_ptr()),
                    KernelArg::U64(t_buf.device_ptr()),
                    KernelArg::F32(scale),
                    KernelArg::U32(len as u32),
                    KernelArg::U32(size as u32),
                    KernelArg::U32(inner as u32),
                ],
            )
            .map_err(|e| crate::TensorError(format!("CUDA ce-backward launch failed — {e}")))?;
    }
    if crate::watch::enabled() {
        crate::cuda_scan::record(
            &out_buf,
            logits.len(),
            "crossEntropy",
            &[logits.clone(), probs.clone()],
        )?;
    }
    Ok(Tensor::raw_cuda(logits.axes.clone(), out_buf))
}

/// One thread per logit element — the block decomposition names the cell and
/// the class position; subtract one at the target, scale everything.
fn ce_backward_ptx() -> &'static str {
    r"
.version 8.0
.target sm_75
.address_size 64

.visible .entry ce_bwd(
    .param .u64 ce_bwd_out,
    .param .u64 ce_bwd_probs,
    .param .u64 ce_bwd_targets,
    .param .f32 ce_bwd_scale,
    .param .u32 ce_bwd_len,
    .param .u32 ce_bwd_size,
    .param .u32 ce_bwd_inner
)
{
    .reg .u32 %r<16>;
    .reg .u64 %rd<7>;
    .reg .f32 %f<6>;
    .reg .pred %p<4>;

    ld.param.u64 %rd1, [ce_bwd_out];
    ld.param.u64 %rd2, [ce_bwd_probs];
    ld.param.u64 %rd3, [ce_bwd_targets];
    ld.param.f32 %f1, [ce_bwd_scale];
    ld.param.u32 %r1, [ce_bwd_len];
    ld.param.u32 %r2, [ce_bwd_size];
    ld.param.u32 %r3, [ce_bwd_inner];

    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ntid.x;
    mov.u32 %r6, %tid.x;
    mad.lo.u32 %r4, %r4, %r5, %r6;
    setp.ge.u32 %p1, %r4, %r1;
    @%p1 bra DONE;

    // block decomposition: o, then class position c, then inner i.
    mad.lo.u32 %r7, %r2, %r3, 0;
    div.u32 %r8, %r4, %r7;
    rem.u32 %r9, %r4, %r7;
    div.u32 %r10, %r9, %r3;
    rem.u32 %r11, %r9, %r3;
    // cell id = o*inner + i; target class for this cell.
    mad.lo.u32 %r12, %r8, %r3, %r11;
    mad.wide.u32 %rd4, %r12, 4, %rd3;
    ld.global.f32 %f2, [%rd4];
    cvt.rzi.u32.f32 %r13, %f2;

    mad.wide.u32 %rd5, %r4, 4, %rd2;
    ld.global.f32 %f3, [%rd5];
    setp.eq.u32 %p2, %r10, %r13;
    @!%p2 bra SCALE;
    sub.rn.f32 %f3, %f3, 0f3F800000;
SCALE:
    mul.rn.f32 %f3, %f3, %f1;
    mad.wide.u32 %rd6, %r4, 4, %rd1;
    st.global.f32 [%rd6], %f3;

DONE:
    ret;
}
"
}

/// Promote a rank-0 CPU scalar onto the device of a CUDA tensor — the one
/// principled exception to "no silent transfers", and the reasoning is written
/// in `binary`'s dispatch: a scalar is a value, not a placement. One word
/// across the bus; the broadcast machinery does the rest with stride zero,
/// exactly as it does on the host.
pub(crate) fn promote_scalar_cuda(scalar: &Rc<Tensor>, like: &Rc<Tensor>) -> Result<Rc<Tensor>> {
    let Storage::Cuda(buf) = &like.storage else {
        return err("promote_scalar_cuda against a CPU tensor — dispatch bug");
    };
    debug_assert_eq!(scalar.len(), 1);
    let device = buf.device();
    let out_buf = alloc_f32(&device, 1)?;
    out_buf
        .copy_from_host(&scalar.cpu()[0].to_le_bytes())
        .map_err(|e| crate::TensorError(format!("uploading promoted scalar failed — {e}")))?;
    Ok(Tensor::raw_cuda(scalar.axes.clone(), out_buf))
}

/// Gather backward — the scatter-add, done honestly. Each input element's
/// gradient is the sum of the output rows that picked it, and order is bits:
/// the CPU accumulates in ascending index order, so one thread per input
/// element scans the indices in exactly that order and accumulates the
/// matches — the same additions in the same sequence, bit-exact. The cost is
/// a scan per element; the honest note is that embedding tables make this
/// O(input x indices) traffic, and the clever decompositions (sorting,
/// segmented scans) are fusion-slice work — correctness first, measured.
fn scatter_rows_ptx() -> &'static str {
    r"
.version 8.0
.target sm_75
.address_size 64

.visible .entry scatter_rows(
    .param .u64 scatter_rows_out,
    .param .u64 scatter_rows_grad,
    .param .u64 scatter_rows_idx,
    .param .u32 scatter_rows_len,
    .param .u32 scatter_rows_size,
    .param .u32 scatter_rows_inner,
    .param .u32 scatter_rows_jcount
)
{
    .reg .u32 %r<18>;
    .reg .u64 %rd<7>;
    .reg .f32 %f<5>;
    .reg .pred %p<4>;

    ld.param.u64 %rd1, [scatter_rows_out];
    ld.param.u64 %rd2, [scatter_rows_grad];
    ld.param.u64 %rd3, [scatter_rows_idx];
    ld.param.u32 %r1, [scatter_rows_len];
    ld.param.u32 %r2, [scatter_rows_size];
    ld.param.u32 %r3, [scatter_rows_inner];
    ld.param.u32 %r4, [scatter_rows_jcount];

    mov.u32 %r5, %ctaid.x;
    mov.u32 %r6, %ntid.x;
    mov.u32 %r7, %tid.x;
    mad.lo.u32 %r5, %r5, %r6, %r7;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra DONE;

    // input element decomposition: (o, c, i) - c the row within the table.
    mad.lo.u32 %r8, %r2, %r3, 0;
    div.u32 %r9, %r5, %r8;
    rem.u32 %r10, %r5, %r8;
    div.u32 %r11, %r10, %r3;
    rem.u32 %r12, %r10, %r3;

    // scan indices in ascending order, accumulating matches - the CPU's order.
    mov.u32 %r13, 0;
    mov.f32 %f1, 0f00000000;
SCAN:
    setp.ge.u32 %p2, %r13, %r4;
    @%p2 bra WRITE;
    mad.wide.u32 %rd4, %r13, 4, %rd3;
    ld.global.f32 %f2, [%rd4];
    cvt.rzi.u32.f32 %r14, %f2;
    setp.eq.u32 %p3, %r14, %r11;
    @!%p3 bra NEXT;
    // contribution src = (o * jcount + j) * inner + i
    mad.lo.u32 %r15, %r9, %r4, %r13;
    mad.lo.u32 %r15, %r15, %r3, %r12;
    mad.wide.u32 %rd5, %r15, 4, %rd2;
    ld.global.f32 %f3, [%rd5];
    add.rn.f32 %f1, %f1, %f3;
NEXT:
    add.u32 %r13, %r13, 1;
    bra SCAN;

WRITE:
    mad.wide.u32 %rd6, %r5, 4, %rd1;
    st.global.f32 [%rd6], %f1;

DONE:
    ret;
}
"
}

/// Gather backward on device — zero-initialized output, the ordered scan.
pub(crate) fn gather_backward_cuda(
    input: &Rc<Tensor>,
    indices_host: &[f32],
    grad_out: &Rc<Tensor>,
    pos: usize,
) -> Result<Rc<Tensor>> {
    let Storage::Cuda(g_buf) = &grad_out.storage else {
        return err("gather_backward_cuda with CPU gradient — dispatch bug");
    };
    let size = input.axes[pos].size;
    let inner: usize = input.axes[pos + 1..].iter().map(|a| a.size).product();
    let jcount = indices_host.len();
    let len = input.len();
    fits_u32(len, "gather-backward input length")?;
    let device = g_buf.device();
    let i_bytes: Vec<u8> = indices_host.iter().flat_map(|f| f.to_le_bytes()).collect();
    let i_buf = alloc_f32(&device, jcount)?;
    i_buf
        .copy_from_host(&i_bytes)
        .map_err(|e| crate::TensorError(format!("uploading scatter indices failed — {e}")))?;
    // The output starts at zero — the scan adds contributions, never assigns.
    let zeros: Vec<u8> = vec![0u8; len.max(1) * 4];
    let out_buf = alloc_f32(&device, len)?;
    out_buf
        .copy_from_host(&zeros)
        .map_err(|e| crate::TensorError(format!("zeroing scatter output failed — {e}")))?;
    if len > 0 {
        let name = "scatter_rows";
        let device_key = device.ordinal() as u64;
        let cache_key = (device_key, name.to_string(), 0);
        let cached = MODULES.with(|m| m.borrow().get(&cache_key).cloned());
        let module = match cached {
            Some(m) => m,
            None => {
                let module = Rc::new(device.load_ptx(scatter_rows_ptx()).map_err(|e| {
                    crate::TensorError(format!("scatter PTX rejected — engine bug: {e}"))
                })?);
                MODULES.with(|m| m.borrow_mut().insert(cache_key, module.clone()));
                module
            }
        };
        let kernel = module
            .kernel(name)
            .map_err(|e| crate::TensorError(format!("kernel {name} missing — engine bug: {e}")))?;
        kernel
            .launch(
                (len as u32).div_ceil(128),
                128,
                &[
                    KernelArg::U64(out_buf.device_ptr()),
                    KernelArg::U64(g_buf.device_ptr()),
                    KernelArg::U64(i_buf.device_ptr()),
                    KernelArg::U32(len as u32),
                    KernelArg::U32(size as u32),
                    KernelArg::U32(inner as u32),
                    KernelArg::U32(jcount as u32),
                ],
            )
            .map_err(|e| crate::TensorError(format!("CUDA scatter launch failed — {e}")))?;
    }
    if crate::watch::enabled() {
        crate::cuda_scan::record(
            &out_buf,
            input.len(),
            "gather",
            &[input.clone(), grad_out.clone()],
        )?;
    }
    Ok(Tensor::raw_cuda(input.axes.clone(), out_buf))
}

/// Narrow backward — the inverse scatter: output gradient written back into
/// its window, zeros elsewhere. One thread per input element; the window test
/// is arithmetic, the copy a copy — bit-exact trivially.
fn narrow_backward_ptx() -> &'static str {
    r"
.version 8.0
.target sm_75
.address_size 64

.visible .entry narrow_bwd(
    .param .u64 narrow_bwd_out,
    .param .u64 narrow_bwd_grad,
    .param .u32 narrow_bwd_len,
    .param .u32 narrow_bwd_size,
    .param .u32 narrow_bwd_inner,
    .param .u32 narrow_bwd_start,
    .param .u32 narrow_bwd_nlen
)
{
    .reg .u32 %r<16>;
    .reg .u64 %rd<6>;
    .reg .f32 %f<3>;
    .reg .pred %p<4>;

    ld.param.u64 %rd1, [narrow_bwd_out];
    ld.param.u64 %rd2, [narrow_bwd_grad];
    ld.param.u32 %r1, [narrow_bwd_len];
    ld.param.u32 %r2, [narrow_bwd_size];
    ld.param.u32 %r3, [narrow_bwd_inner];
    ld.param.u32 %r4, [narrow_bwd_start];
    ld.param.u32 %r5, [narrow_bwd_nlen];

    mov.u32 %r6, %ctaid.x;
    mov.u32 %r7, %ntid.x;
    mov.u32 %r8, %tid.x;
    mad.lo.u32 %r6, %r6, %r7, %r8;
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra DONE;

    // input decomposition: (o, c, i) along the narrowed axis.
    mad.lo.u32 %r9, %r2, %r3, 0;
    div.u32 %r10, %r6, %r9;
    rem.u32 %r11, %r6, %r9;
    div.u32 %r12, %r11, %r3;
    rem.u32 %r13, %r11, %r3;

    mov.f32 %f1, 0f00000000;
    // inside the window? c in [start, start+nlen)
    setp.lt.u32 %p2, %r12, %r4;
    @%p2 bra WRITE;
    add.u32 %r14, %r4, %r5;
    setp.ge.u32 %p3, %r12, %r14;
    @%p3 bra WRITE;
    // src = (o * nlen + (c - start)) * inner + i
    sub.u32 %r15, %r12, %r4;
    mad.lo.u32 %r15, %r10, %r5, %r15;
    mad.lo.u32 %r15, %r15, %r3, %r13;
    mad.wide.u32 %rd4, %r15, 4, %rd2;
    ld.global.f32 %f1, [%rd4];
WRITE:
    mad.wide.u32 %rd5, %r6, 4, %rd1;
    st.global.f32 [%rd5], %f1;

DONE:
    ret;
}
"
}

/// Narrow backward on device — window test plus copy, nothing else.
pub(crate) fn narrow_backward_cuda(
    input: &Rc<Tensor>,
    grad_out: &Rc<Tensor>,
    pos: usize,
    start: usize,
    len: usize,
) -> Result<Rc<Tensor>> {
    let Storage::Cuda(g_buf) = &grad_out.storage else {
        return err("narrow_backward_cuda with CPU gradient — dispatch bug");
    };
    let size = input.axes[pos].size;
    let inner: usize = input.axes[pos + 1..].iter().map(|a| a.size).product();
    let total = input.len();
    fits_u32(total, "narrow-backward input length")?;
    let device = g_buf.device();
    let out_buf = alloc_f32(&device, total)?;
    if total > 0 {
        let name = "narrow_bwd";
        let device_key = device.ordinal() as u64;
        let cache_key = (device_key, name.to_string(), 0);
        let cached = MODULES.with(|m| m.borrow().get(&cache_key).cloned());
        let module = match cached {
            Some(m) => m,
            None => {
                let module = Rc::new(device.load_ptx(narrow_backward_ptx()).map_err(|e| {
                    crate::TensorError(format!("narrow-backward PTX rejected — engine bug: {e}"))
                })?);
                MODULES.with(|m| m.borrow_mut().insert(cache_key, module.clone()));
                module
            }
        };
        let kernel = module
            .kernel(name)
            .map_err(|e| crate::TensorError(format!("kernel {name} missing — engine bug: {e}")))?;
        kernel
            .launch(
                (total as u32).div_ceil(128),
                128,
                &[
                    KernelArg::U64(out_buf.device_ptr()),
                    KernelArg::U64(g_buf.device_ptr()),
                    KernelArg::U32(total as u32),
                    KernelArg::U32(size as u32),
                    KernelArg::U32(inner as u32),
                    KernelArg::U32(start as u32),
                    KernelArg::U32(len as u32),
                ],
            )
            .map_err(|e| crate::TensorError(format!("CUDA narrow-backward launch failed — {e}")))?;
    }
    Ok(Tensor::raw_cuda(input.axes.clone(), out_buf))
}

/// The fused Adam step on device — one kernel where the unfused composition
/// launches twelve. Bit-exactness within the device is the whole discipline:
/// per element the same operations in the same order as the unfused kernels
/// would execute, including the lg2/ex2 hardware path for the half power,
/// because that is what pow_const(0.5) generates. Constants arrive precomputed
/// through the f64-narrowing path — see adam.rs for why that is not negotiable.
fn adam_step_ptx() -> &'static str {
    r"
.version 8.0
.target sm_75
.address_size 64

.visible .entry adam_step(
    .param .u64 adam_step_pn,
    .param .u64 adam_step_mn,
    .param .u64 adam_step_vn,
    .param .u64 adam_step_p,
    .param .u64 adam_step_g,
    .param .u64 adam_step_m,
    .param .u64 adam_step_v,
    .param .u32 adam_step_len,
    .param .f32 adam_step_lr,
    .param .f32 adam_step_beta1,
    .param .f32 adam_step_om1,
    .param .f32 adam_step_beta2,
    .param .f32 adam_step_om2,
    .param .f32 adam_step_eps
)
{
    .reg .u32 %r<6>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<24>;
    .reg .pred %p<2>;

    ld.param.u64 %rd1, [adam_step_pn];
    ld.param.u64 %rd2, [adam_step_mn];
    ld.param.u64 %rd3, [adam_step_vn];
    ld.param.u64 %rd4, [adam_step_p];
    ld.param.u64 %rd5, [adam_step_g];
    ld.param.u64 %rd6, [adam_step_m];
    ld.param.u64 %rd7, [adam_step_v];
    ld.param.u32 %r1, [adam_step_len];
    ld.param.f32 %f14, [adam_step_lr];
    ld.param.f32 %f15, [adam_step_beta1];
    ld.param.f32 %f16, [adam_step_om1];
    ld.param.f32 %f17, [adam_step_beta2];
    ld.param.f32 %f18, [adam_step_om2];
    ld.param.f32 %f19, [adam_step_eps];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r2, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r2, %r1;
    @%p1 bra DONE;

    // loads
    shl.b32 %r5, %r2, 2;
    cvt.u64.u32 %rd8, %r5;
    add.u64 %rd9, %rd4, %rd8;
    ld.global.f32 %f1, [%rd9];
    add.u64 %rd9, %rd5, %rd8;
    ld.global.f32 %f2, [%rd9];
    add.u64 %rd9, %rd6, %rd8;
    ld.global.f32 %f3, [%rd9];
    add.u64 %rd9, %rd7, %rd8;
    ld.global.f32 %f4, [%rd9];

    // mn = m*beta1 + g*om1 - two multiplies then the add, the exact order
    mul.rn.f32 %f5, %f3, %f15;
    mul.rn.f32 %f6, %f2, %f16;
    add.rn.f32 %f7, %f5, %f6;
    // vn = v*beta2 + (g*g)*om2
    mul.rn.f32 %f8, %f4, %f17;
    mul.rn.f32 %f9, %f2, %f2;
    mul.rn.f32 %f10, %f9, %f18;
    add.rn.f32 %f11, %f8, %f10;
    // w1 = mn*lr; w2 = vn^0.5 through the pow_const hardware path; w3 = w2+eps
    mul.rn.f32 %f12, %f7, %f14;
    lg2.approx.f32 %f13, %f11;
    mul.rn.f32 %f13, %f13, 0f3F000000;
    ex2.approx.f32 %f13, %f13;
    add.rn.f32 %f13, %f13, %f19;
    // w4 = w1/w3; pn = p - w4
    div.rn.f32 %f20, %f12, %f13;
    sub.rn.f32 %f21, %f1, %f20;

    // stores
    add.u64 %rd9, %rd1, %rd8;
    st.global.f32 [%rd9], %f21;
    add.u64 %rd9, %rd2, %rd8;
    st.global.f32 [%rd9], %f7;
    add.u64 %rd9, %rd3, %rd8;
    st.global.f32 [%rd9], %f11;

DONE:
    ret;
}
"
}

/// The fused step on device: three output allocations, one launch.
pub(crate) fn adam_step_cuda(
    p: &Rc<Tensor>,
    g: &Rc<Tensor>,
    m: &Rc<Tensor>,
    v: &Rc<Tensor>,
    lr: f32,
    c: &crate::adam::AdamConstants,
) -> Result<crate::adam::AdamStep> {
    let (Storage::Cuda(p_buf), Storage::Cuda(g_buf), Storage::Cuda(m_buf), Storage::Cuda(v_buf)) =
        (&p.storage, &g.storage, &m.storage, &v.storage)
    else {
        return err("adam_step_cuda reached with CPU storage - dispatch bug in the engine");
    };
    let device = p_buf.device();
    let len = p.len();
    let pn_buf = alloc_f32(&device, len)?;
    let mn_buf = alloc_f32(&device, len)?;
    let vn_buf = alloc_f32(&device, len)?;
    if len > 0 {
        fits_u32(len, "adam step length")?;
        let name = "adam_step";
        let device_key = device.ordinal() as u64;
        let cache_key = (device_key, name.to_string(), 0);
        let cached = MODULES.with(|mm| mm.borrow().get(&cache_key).cloned());
        let module = match cached {
            Some(mo) => mo,
            None => {
                let mo = Rc::new(device.load_ptx(adam_step_ptx()).map_err(|e| {
                    crate::TensorError(format!("adam PTX rejected - engine bug: {e}"))
                })?);
                MODULES.with(|mm| mm.borrow_mut().insert(cache_key, mo.clone()));
                mo
            }
        };
        let kernel = module
            .kernel(name)
            .map_err(|e| crate::TensorError(format!("kernel {name} missing - engine bug: {e}")))?;
        kernel
            .launch(
                (len as u32).div_ceil(128),
                128,
                &[
                    KernelArg::U64(pn_buf.device_ptr()),
                    KernelArg::U64(mn_buf.device_ptr()),
                    KernelArg::U64(vn_buf.device_ptr()),
                    KernelArg::U64(p_buf.device_ptr()),
                    KernelArg::U64(g_buf.device_ptr()),
                    KernelArg::U64(m_buf.device_ptr()),
                    KernelArg::U64(v_buf.device_ptr()),
                    KernelArg::U32(len as u32),
                    KernelArg::F32(lr),
                    KernelArg::F32(c.beta1),
                    KernelArg::F32(c.om1),
                    KernelArg::F32(c.beta2),
                    KernelArg::F32(c.om2),
                    KernelArg::F32(c.eps),
                ],
            )
            .map_err(|e| crate::TensorError(format!("CUDA adam launch failed - {e}")))?;
    }
    let axes = p.axes.clone();
    Ok((
        Tensor::raw_cuda(axes.clone(), pn_buf),
        Tensor::raw_cuda(axes.clone(), mn_buf),
        Tensor::raw_cuda(axes, vn_buf),
    ))
}

fn reduce_ptx() -> &'static str {
    r"
.version 8.0
.target sm_75
.address_size 64

.visible .entry reduce_f32(
    .param .u64 reduce_f32_out,
    .param .u64 reduce_f32_in,
    .param .u32 reduce_f32_nout,
    .param .u32 reduce_f32_fiber,
    .param .f32 reduce_f32_count,
    .param .u32 reduce_f32_divide
)
{
    .reg .u32 %r<8>;
    .reg .u64 %rd<5>;
    .reg .f32 %f<4>;
    .reg .pred %p<4>;

    ld.param.u64 %rd1, [reduce_f32_out];
    ld.param.u64 %rd2, [reduce_f32_in];
    ld.param.u32 %r1, [reduce_f32_nout];
    ld.param.u32 %r2, [reduce_f32_fiber];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %ntid.x;
    mov.u32 %r5, %tid.x;
    mad.lo.u32 %r3, %r3, %r4, %r5;

    setp.ge.u32 %p1, %r3, %r1;
    @%p1 bra DONE;

    // in base = gid * fiber, sequential accumulation in flat order.
    mov.u32 %r6, %r3;
    mad.lo.u32 %r6, %r3, %r2, 0;
    mov.u32 %r7, 0;
    mov.f32 %f1, 0f00000000;

LOOP:
    setp.ge.u32 %p2, %r7, %r2;
    @%p2 bra TAIL;
    add.u32 %r5, %r6, %r7;
    mad.wide.u32 %rd3, %r5, 4, %rd2;
    ld.global.f32 %f2, [%rd3];
    add.rn.f32 %f1, %f1, %f2;
    add.u32 %r7, %r7, 1;
    bra LOOP;

TAIL:
    ld.param.u32 %r5, [reduce_f32_divide];
    setp.eq.u32 %p3, %r5, 0;
    @%p3 bra STORE;
    ld.param.f32 %f3, [reduce_f32_count];
    div.rn.f32 %f1, %f1, %f3;

STORE:
    mad.wide.u32 %rd4, %r3, 4, %rd1;
    st.global.f32 [%rd4], %f1;

DONE:
    ret;
}
"
}

/// Sum or mean over axes on CUDA-resident input — canonicalize, then the
/// serial-fiber kernel. Division by count for mean happens in the kernel,
/// bit-for-bit the CPU's own `total / count`.
pub(crate) fn reduce_cuda(
    x: &Rc<Tensor>,
    over: &[String],
    divide_by_count: bool,
    op: Op,
) -> Result<Rc<Tensor>> {
    let out_axes: Vec<Axis> = x
        .axes
        .iter()
        .filter(|a| !over.contains(&a.name))
        .cloned()
        .collect();
    let out_len: usize = out_axes.iter().map(|a| a.size).product::<usize>().max(1);
    // Canonical order: kept axes in original order, then reduced in original
    // mutual order — the bit-exactness argument lives in reduce_ptx's docs.
    let canon_axes: Vec<Axis> = x
        .axes
        .iter()
        .filter(|a| !over.contains(&a.name))
        .chain(x.axes.iter().filter(|a| over.contains(&a.name)))
        .cloned()
        .collect();
    let fiber_len: usize = over
        .iter()
        .map(|n| x.axis(n).map_or(1, |a| a.size))
        .product();
    fits_u32(out_len, "reduction output length")?;
    fits_u32(fiber_len, "reduction fiber length")?;

    let canon_buf = arrange_cuda_buffer(x, &canon_axes)?;
    let device = canon_buf.device();
    let out_buf = alloc_f32(&device, out_len)?;

    if out_len > 0 && fiber_len > 0 {
        let name = "reduce_f32";
        let device_key = device.ordinal() as u64;
        let cached = MODULES.with(|m| m.borrow().get(&(device_key, name.to_string(), 0)).cloned());
        let module = match cached {
            Some(m) => m,
            None => {
                let module = Rc::new(device.load_ptx(reduce_ptx()).map_err(|e| {
                    crate::TensorError(format!("reduction PTX rejected — engine bug: {e}"))
                })?);
                MODULES.with(|m| {
                    m.borrow_mut()
                        .insert((device_key, name.to_string(), 0), module.clone())
                });
                module
            }
        };
        let kernel = module
            .kernel(name)
            .map_err(|e| crate::TensorError(format!("kernel {name} missing — engine bug: {e}")))?;
        let count = fiber_len as f32;
        kernel
            .launch(
                (out_len as u32).div_ceil(128),
                128,
                &[
                    KernelArg::U64(out_buf.device_ptr()),
                    KernelArg::U64(canon_buf.device_ptr()),
                    KernelArg::U32(out_len as u32),
                    KernelArg::U32(fiber_len as u32),
                    KernelArg::F32(count),
                    KernelArg::U32(u32::from(divide_by_count)),
                ],
            )
            .map_err(|e| crate::TensorError(format!("CUDA reduction launch failed — {e}")))?;
    }

    produced_cuda(
        op,
        vec![x.clone()],
        out_axes,
        out_buf,
        crate::CudaScan::Scan,
    )
}
