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
fn binary_ptx(name: &str, core: &str, rank: usize) -> String {
    let mut params = String::new();
    for pos in 0..rank {
        params.push_str(&format!(
            "    .param .u32 {name}_sz{pos},\n    .param .u32 {name}_as{pos},\n    .param .u32 {name}_bs{pos},\n"
        ));
    }
    // Strip the trailing comma of the final parameter line.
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
    .reg .u32 %r<12>;
    .reg .u64 %rd<6>;
    .reg .f32 %f<4>;
    .reg .pred %p<3>;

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
) -> Result<(Rc<CudaModule>, String)> {
    let key_str = binary_op_key(op);
    let name = format!("ew_{key_str}_r{rank}");
    let device_key = device.ordinal() as u64;
    let cached = MODULES.with(|m| {
        m.borrow()
            .get(&(device_key, key_str.to_string(), rank))
            .cloned()
    });
    if let Some(module) = cached {
        return Ok((module, name));
    }
    let core =
        binary_core(op).expect("binary_core covers every dispatched op - dispatch bug otherwise");
    let ptx = binary_ptx(&name, core, rank);
    let module = Rc::new(device.load_ptx(&ptx).map_err(|e| {
        crate::TensorError(format!(
            "generated PTX for {name} was rejected - engine bug: {e}"
        ))
    })?);
    MODULES.with(|m| {
        m.borrow_mut()
            .insert((device_key, key_str.to_string(), rank), module.clone())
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

    let out_buf = device
        .alloc(len * 4)
        .map_err(|e| crate::TensorError(format!("allocating {len} f32 on the GPU failed - {e}")))?;

    if len > 0 {
        let (module, name) = module_for(&device, &op, rank)?;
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
        kernel
            .launch(len.div_ceil(128) as u32, 128, &args)
            .map_err(|e| crate::TensorError(format!("CUDA elementwise launch failed - {e}")))?;
    }

    Ok(produced_cuda(
        op,
        vec![a.clone(), b.clone()],
        axes.to_vec(),
        out_buf,
    ))
}

/// Data movement on-device — the CUDA path of `arrange`'s general case.
/// One generalized gather kernel, monomorphized per rank, copies each output
/// element from its strided source position. Bit-exact trivially: a copy is
/// a copy, on every device in the world.
pub(crate) fn arrange_cuda(tensor: &Rc<Tensor>, axes: &[Axis]) -> Result<Rc<Tensor>> {
    let out_buf = arrange_cuda_buffer(tensor, axes)?;
    Ok(produced_cuda(
        Op::Arrange {
            axes: axes.to_vec(),
        },
        vec![tensor.clone()],
        axes.to_vec(),
        out_buf,
    ))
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

    let out_buf = device.alloc((out_len * 4).max(4)).map_err(|e| {
        crate::TensorError(format!("allocating arrange output on the GPU failed - {e}"))
    })?;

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
                        .insert((device_key, key_str.to_string(), rank), module.clone())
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
    let out_buf = device.alloc((out_len * 4).max(4)).map_err(|e| {
        crate::TensorError(format!(
            "allocating contraction output on the GPU failed - {e}"
        ))
    })?;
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
fn unary_ptx(name: &str, core: &str) -> String {
    format!(
        r"
.version 8.0
.target sm_75
.address_size 64

.visible .entry {name}(
    .param .u64 {name}_out,
    .param .u64 {name}_in,
    .param .u32 {name}_len
)
{{
    .reg .u32 %r<8>;
    .reg .u64 %rd<5>;
    .reg .f32 %f<6>;
    .reg .pred %p<3>;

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
    let out_buf = device.alloc((len * 4).max(4)).map_err(|e| {
        crate::TensorError(format!("allocating unary output on the GPU failed - {e}"))
    })?;
    if len > 0 {
        let key = unary_op_key(&op);
        let name = format!("un_{key}");
        let device_key = device.ordinal() as u64;
        let cache_key = (device_key, key.clone(), 0);
        let cached = MODULES.with(|m| m.borrow().get(&cache_key).cloned());
        let module = match cached {
            Some(m) => m,
            None => {
                let core = unary_core(&op)
                    .expect("unary_core covers every dispatched op - dispatch bug otherwise");
                let module = Rc::new(device.load_ptx(&unary_ptx(&name, &core)).map_err(|e| {
                    crate::TensorError(format!(
                        "generated PTX for {name} was rejected - engine bug: {e}"
                    ))
                })?);
                MODULES.with(|m| m.borrow_mut().insert(cache_key, module.clone()));
                module
            }
        };
        let kernel = module
            .kernel(&name)
            .map_err(|e| crate::TensorError(format!("kernel {name} missing - engine bug: {e}")))?;
        kernel
            .launch(
                (len as u32).div_ceil(128),
                128,
                &[
                    KernelArg::U64(out_buf.device_ptr()),
                    KernelArg::U64(in_buf.device_ptr()),
                    KernelArg::U32(len as u32),
                ],
            )
            .map_err(|e| crate::TensorError(format!("CUDA unary launch failed - {e}")))?;
    }
    Ok(produced_cuda(op, vec![x.clone()], x.axes.clone(), out_buf))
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
    let out_buf = device.alloc((len * 4).max(4)).map_err(|e| {
        crate::TensorError(format!("allocating softmax output on the GPU failed — {e}"))
    })?;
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
    Ok(produced_cuda(
        Op::Softmax {
            over: over.to_string(),
        },
        vec![x.clone()],
        x.axes.clone(),
        out_buf,
    ))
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
    let out_buf = device.alloc((out_len * 4).max(4)).map_err(|e| {
        crate::TensorError(format!("allocating copy output on the GPU failed — {e}"))
    })?;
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
    Ok(produced_cuda(
        Op::Narrow {
            over: x.axes[pos].name.clone(),
            start,
            len,
        },
        vec![x.clone()],
        out_axes,
        out_buf,
    ))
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
    let idx_buf = device.alloc((jcount * 4).max(4)).map_err(|e| {
        crate::TensorError(format!("allocating gather indices on the GPU failed — {e}"))
    })?;
    idx_buf
        .copy_from_host(&idx_bytes)
        .map_err(|e| crate::TensorError(format!("uploading gather indices failed — {e}")))?;
    let out_buf = device.alloc((out_len * 4).max(4)).map_err(|e| {
        crate::TensorError(format!("allocating gather output on the GPU failed — {e}"))
    })?;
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
    Ok(produced_cuda(
        Op::Gather {
            over: x.axes[pos].name.clone(),
        },
        vec![x.clone(), indices.clone()],
        axes,
        out_buf,
    ))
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
    let out_buf = device.alloc((cells * 4).max(4)).map_err(|e| {
        crate::TensorError(format!("allocating argmax output on the GPU failed — {e}"))
    })?;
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
    Ok(produced_cuda(
        Op::Argmax {
            over: x.axes[pos].name.clone(),
        },
        vec![x.clone()],
        axes,
        out_buf,
    ))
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
    let t_buf = device.alloc((cells * 4).max(4)).map_err(|e| {
        crate::TensorError(format!(
            "allocating cross-entropy targets on the GPU failed — {e}"
        ))
    })?;
    t_buf
        .copy_from_host(&t_bytes)
        .map_err(|e| crate::TensorError(format!("uploading targets failed — {e}")))?;
    let cells_buf = device.alloc((cells * 4).max(4)).map_err(|e| {
        crate::TensorError(format!(
            "allocating cross-entropy cells on the GPU failed — {e}"
        ))
    })?;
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
    let out_buf = device.alloc((out_len * 4).max(4)).map_err(|e| {
        crate::TensorError(format!("allocating concat output on the GPU failed — {e}"))
    })?;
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
    Ok(produced_cuda(
        Op::Concat {
            over: over.to_string(),
            left: xs,
        },
        vec![x.clone(), y.clone()],
        out_axes,
        out_buf,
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
    let out_buf = device.alloc((out_len * 4).max(4)).map_err(|e| {
        crate::TensorError(format!(
            "allocating reduction output on the GPU failed — {e}"
        ))
    })?;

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

    Ok(produced_cuda(op, vec![x.clone()], out_axes, out_buf))
}
