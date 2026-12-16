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
type ModuleKey = (u64, &'static str, usize);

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
    let cached = MODULES.with(|m| m.borrow().get(&(device_key, key_str, rank)).cloned());
    if let Some(module) = cached {
        return Ok((module, name));
    }
    let core =
        binary_core(op).expect("binary_core covers every dispatched op — dispatch bug otherwise");
    let ptx = binary_ptx(&name, core, rank);
    let module = Rc::new(device.load_ptx(&ptx).map_err(|e| {
        crate::TensorError(format!(
            "generated PTX for {name} was rejected — engine bug: {e}"
        ))
    })?);
    MODULES.with(|m| {
        m.borrow_mut()
            .insert((device_key, key_str, rank), module.clone())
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
            "CUDA elementwise kernels decompose up to rank {MAX_RANK} — this broadcast has rank {rank}; \
             reported rather than truncated"
        ));
    }
    let (Storage::Cuda(a_buf), Storage::Cuda(b_buf)) = (&a.storage, &b.storage) else {
        return err("binary_cuda reached with CPU storage — dispatch bug in the engine");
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
        .map_err(|e| crate::TensorError(format!("allocating {len} f32 on the GPU failed — {e}")))?;

    if len > 0 {
        let (module, name) = module_for(&device, &op, rank)?;
        let kernel = module
            .kernel(&name)
            .map_err(|e| crate::TensorError(format!("kernel {name} missing — engine bug: {e}")))?;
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
            .map_err(|e| crate::TensorError(format!("CUDA elementwise launch failed — {e}")))?;
    }

    Ok(produced_cuda(
        op,
        vec![a.clone(), b.clone()],
        axes.to_vec(),
        out_buf,
    ))
}
