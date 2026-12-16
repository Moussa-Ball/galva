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
