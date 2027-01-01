//! Forward operations on named-axis tensors.
//!
//! Semantics (the heart of Galva):
//! - Binary operations match axes **by name**. An axis present in only one operand
//!   broadcasts; a shared name with different sizes is an error in plain words.
//! - Contraction (`dot`) sums over named axes; other shared names are batch
//!   dimensions matched elementwise — exactly batched matrix multiplication.
//! - Reductions remove axes by name.

// Index arithmetic here is inherently strided; explicit indices read truer.
#![allow(clippy::needless_range_loop)]

use std::rc::Rc;

use crate::{
    Axis, Op, Result, Storage, Tensor, TensorError, arrange, err, produced, produced_fused,
    strides_of, watch,
};

// ---- elementwise binary with named broadcasting ----

fn broadcast_axes(a: &Tensor, b: &Tensor) -> Result<Vec<Axis>> {
    let mut axes: Vec<Axis> = a.axes.clone();
    for axis in &b.axes {
        match a.axis(&axis.name) {
            Some(existing) => {
                if existing.size != axis.size && existing.size != 1 && axis.size != 1 {
                    return err(format!(
                        "these shapes don't fit together: axis `{}` is {} on one side and {} on the other",
                        axis.name, existing.size, axis.size
                    ));
                }
                // A size-1 axis expands to the larger size.
                if existing.size == 1 && axis.size != 1 {
                    let pos = axes.iter().position(|x| x.name == axis.name).unwrap();
                    axes[pos].size = axis.size;
                }
            }
            None => axes.push(axis.clone()),
        }
    }
    Ok(axes)
}

fn binary(
    a: &Rc<Tensor>,
    b: &Rc<Tensor>,
    op: Op,
    f: impl Fn(f32, f32) -> f32,
) -> Result<Rc<Tensor>> {
    let axes = broadcast_axes(a, b)?;
    let _t = crate::census::time_op(
        match op {
            Op::Add => "t_add",
            Op::Sub => "t_sub",
            Op::Mul => "t_mul",
            Op::Div => "t_div",
            _ => "t_binary",
        },
        0,
    );

    // Device dispatch comes before every fast path (ADR 0017): residency decides
    // who computes, never a silent transfer — with one principled exception,
    // documented rather than hidden: a rank-0 CPU scalar is not a placement at
    // all but a pure value that materialized from a literal. It has no device
    // semantics of its own, so meeting a CUDA tensor it promotes — one word
    // across the bus, exactly once per scalar per operation. A CPU tensor with
    // real shape is a different matter: it represents data that lives somewhere,
    // and mixing it still errors in plain words.
    match (&a.storage, &b.storage) {
        (Storage::Cuda(_), Storage::Cuda(_)) => {
            return crate::cuda::binary_cuda(a, b, op, &axes);
        }
        (Storage::Cuda(_), Storage::Cpu(_)) if b.len() == 1 => {
            let promoted = crate::cuda::promote_scalar_cuda(b, a)?;
            return crate::cuda::binary_cuda(a, &promoted, op, &axes);
        }
        (Storage::Cpu(_), Storage::Cuda(_)) if a.len() == 1 => {
            let promoted = crate::cuda::promote_scalar_cuda(a, b)?;
            return crate::cuda::binary_cuda(&promoted, b, op, &axes);
        }
        (Storage::Cuda(_), _) | (_, Storage::Cuda(_)) => {
            return err(
                "one operand lives on the GPU and the other on the CPU — operations                  never transfer silently. Move data explicitly with `device`"
                    .to_string(),
            );
        }
        _ => {}
    }

    // Fast path — same axes in the same order (the common case: residuals,
    // gradient accumulation, weight arithmetic). Element i means the same
    // coordinates on both sides, so no index arithmetic at all.
    if a.axes == b.axes {
        let mut nf = 0;
        let data = if watch::enabled() {
            map_binary::<true>(a.cpu(), b.cpu(), &f, &mut nf)
        } else {
            map_binary::<false>(a.cpu(), b.cpu(), &f, &mut nf)
        };
        return finish_binary(op, a, b, axes, data, nf);
    }
    // Fast path — a plain scalar on either side.
    if b.len() == 1 {
        let scalar = b.cpu()[0];
        let mut nf = 0;
        let data = if watch::enabled() {
            map_unary::<true>(a.cpu(), |x| f(x, scalar), &mut nf)
        } else {
            map_unary::<false>(a.cpu(), |x| f(x, scalar), &mut nf)
        };
        return finish_binary(op, a, b, axes, data, nf);
    }
    if a.len() == 1 {
        let scalar = a.cpu()[0];
        let mut nf = 0;
        let data = if watch::enabled() {
            map_unary::<true>(b.cpu(), |y| f(scalar, y), &mut nf)
        } else {
            map_unary::<false>(b.cpu(), |y| f(scalar, y), &mut nf)
        };
        return finish_binary(op, a, b, axes, data, nf);
    }

    // General path: resolve every axis position and stride once, then walk
    // the output incrementally — carries instead of per-element division,
    // and no name lookups in the loop.
    let rank = axes.len();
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
    let len: usize = axes.iter().map(|x| x.size).product();
    let mut data = vec![0.0f32; len];
    let (mut ai, mut bi) = (0usize, 0usize);
    let mut coords = vec![0usize; rank];
    let scan = watch::enabled();
    let mut nf = 0usize;
    for flat in 0..len {
        let r = f(a.cpu()[ai], b.cpu()[bi]);
        // The count is a couple of register operations in a loop already
        // dominated by index arithmetic — no extra memory pass, and the
        // branch predicts perfectly since the level is process-stable.
        nf += (scan && !r.is_finite()) as usize;
        data[flat] = r;
        // Increment coordinates, last axis fastest (row-major). A wrapped
        // axis returns to zero, so its accumulated stride contribution is
        // subtracted back — no division, no modulo, no lookups.
        for pos in (0..rank).rev() {
            coords[pos] += 1;
            ai += a_step[pos];
            bi += b_step[pos];
            if coords[pos] < axes[pos].size {
                break;
            }
            coords[pos] = 0;
            ai -= a_step[pos] * axes[pos].size;
            bi -= b_step[pos] * axes[pos].size;
        }
    }
    finish_binary(op, a, b, axes, data, nf)
}

// ---- fused watch scanning (ADR 0018) ----
//
// The scan is fused into the write loops themselves: counting non-finite
// values costs a couple of integer operations per element in registers, never
// a second memory pass. `SCAN` is a const parameter, so when watch is off the
// counting code does not exist in the binary — the SPEC's `off` costs nothing.
// A nonzero count happens once per run; produced_fused rescans then, in the
// error path, to classify what it reports.

#[inline(always)]
fn accounted<const SCAN: bool>(acc: &mut usize, r: f32) -> f32 {
    if SCAN {
        *acc += (!r.is_finite()) as usize;
    }
    r
}

fn map_binary<const SCAN: bool>(
    a: &[f32],
    b: &[f32],
    f: impl Fn(f32, f32) -> f32,
    nf: &mut usize,
) -> Vec<f32> {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| accounted::<SCAN>(nf, f(*x, *y)))
        .collect()
}

fn map_unary<const SCAN: bool>(x: &[f32], f: impl Fn(f32) -> f32, nf: &mut usize) -> Vec<f32> {
    x.iter().map(|&v| accounted::<SCAN>(nf, f(v))).collect()
}

/// The scan-aware tail of the fused loops. The count is simply passed down:
/// produced_fused looks at it only when watch is on, and when watch is off
/// the count is statically zero anyway — the const-generic loops did not
/// contain the counting code.
fn finish_binary(
    op: Op,
    a: &Rc<Tensor>,
    b: &Rc<Tensor>,
    axes: Vec<Axis>,
    data: Vec<f32>,
    nf: usize,
) -> Result<Rc<Tensor>> {
    produced_fused(op, vec![a.clone(), b.clone()], axes, data, nf)
}

pub fn add(a: &Rc<Tensor>, b: &Rc<Tensor>) -> Result<Rc<Tensor>> {
    binary(a, b, Op::Add, |x, y| x + y)
}

pub fn sub(a: &Rc<Tensor>, b: &Rc<Tensor>) -> Result<Rc<Tensor>> {
    binary(a, b, Op::Sub, |x, y| x - y)
}

pub fn mul(a: &Rc<Tensor>, b: &Rc<Tensor>) -> Result<Rc<Tensor>> {
    binary(a, b, Op::Mul, |x, y| x * y)
}

// Element-wise comparisons — 1.0 where true, 0.0 where false, the
// multiplicative-mask convention. NaN compares false everywhere, exactly
// the IEEE rule the hardware gives. Axes align by name like every
// element-wise operation; broadcasting works the same.

fn bit(flag: bool) -> f32 {
    if flag { 1.0 } else { 0.0 }
}

pub fn cmp_lt(a: &Rc<Tensor>, b: &Rc<Tensor>) -> Result<Rc<Tensor>> {
    binary(a, b, Op::CmpLt, |x, y| bit(x < y))
}

pub fn cmp_lt_eq(a: &Rc<Tensor>, b: &Rc<Tensor>) -> Result<Rc<Tensor>> {
    binary(a, b, Op::CmpLtEq, |x, y| bit(x <= y))
}

pub fn cmp_gt(a: &Rc<Tensor>, b: &Rc<Tensor>) -> Result<Rc<Tensor>> {
    binary(a, b, Op::CmpGt, |x, y| bit(x > y))
}

pub fn cmp_gt_eq(a: &Rc<Tensor>, b: &Rc<Tensor>) -> Result<Rc<Tensor>> {
    binary(a, b, Op::CmpGtEq, |x, y| bit(x >= y))
}

pub fn cmp_eq(a: &Rc<Tensor>, b: &Rc<Tensor>) -> Result<Rc<Tensor>> {
    binary(a, b, Op::CmpEq, |x, y| bit(x == y))
}

pub fn cmp_not_eq(a: &Rc<Tensor>, b: &Rc<Tensor>) -> Result<Rc<Tensor>> {
    binary(a, b, Op::CmpNotEq, |x, y| bit(x != y))
}

pub fn div(a: &Rc<Tensor>, b: &Rc<Tensor>) -> Result<Rc<Tensor>> {
    binary(a, b, Op::Div, |x, y| x / y)
}

// ---- elementwise unary ----

fn unary(x: &Rc<Tensor>, op: Op, f: impl Fn(f32) -> f32) -> Result<Rc<Tensor>> {
    let _t = crate::census::time_op("t_unary", 0);
    if x.on_cuda() {
        return crate::cuda::unary_cuda(x, op);
    }
    let mut nf = 0;
    let data = if watch::enabled() {
        map_unary::<true>(x.cpu(), &f, &mut nf)
    } else {
        map_unary::<false>(x.cpu(), &f, &mut nf)
    };
    produced_fused(op, vec![x.clone()], x.axes.clone(), data, nf)
}

pub fn neg(x: &Rc<Tensor>) -> Result<Rc<Tensor>> {
    unary(x, Op::Neg, |v| -v)
}

pub fn exp(x: &Rc<Tensor>) -> Result<Rc<Tensor>> {
    unary(x, Op::Exp, f32::exp)
}

pub fn log(x: &Rc<Tensor>) -> Result<Rc<Tensor>> {
    unary(x, Op::Log, f32::ln)
}

pub fn sqrt(x: &Rc<Tensor>) -> Result<Rc<Tensor>> {
    unary(x, Op::Sqrt, f32::sqrt)
}

/// Elementwise absolute value — differentiable almost everywhere
/// (subgradient 0 at exactly 0, the standard choice).
pub fn abs(x: &Rc<Tensor>) -> Result<Rc<Tensor>> {
    unary(x, Op::Abs, f32::abs)
}

pub fn tanh(x: &Rc<Tensor>) -> Result<Rc<Tensor>> {
    unary(x, Op::Tanh, f32::tanh)
}

pub fn relu(x: &Rc<Tensor>) -> Result<Rc<Tensor>> {
    unary(x, Op::Relu, |v| v.max(0.0))
}

pub fn sin(x: &Rc<Tensor>) -> Result<Rc<Tensor>> {
    unary(x, Op::Sin, f32::sin)
}

pub fn cos(x: &Rc<Tensor>) -> Result<Rc<Tensor>> {
    unary(x, Op::Cos, f32::cos)
}

pub fn sigmoid(x: &Rc<Tensor>) -> Result<Rc<Tensor>> {
    unary(x, Op::Sigmoid, |v| 1.0 / (1.0 + (-v).exp()))
}

pub fn pow_const(x: &Rc<Tensor>, exponent: f32) -> Result<Rc<Tensor>> {
    unary(x, Op::PowConst(exponent), move |v| v.powf(exponent))
}

/// Scalar base raised to a tensor exponent — `theta ** x`.
pub fn pow_base(base: f32, x: &Rc<Tensor>) -> Result<Rc<Tensor>> {
    unary(x, Op::PowBase(base), move |v| base.powf(v))
}

// ---- reductions ----

fn reduce(x: &Rc<Tensor>, over: &[String], divide_by_count: bool, op: Op) -> Result<Rc<Tensor>> {
    let _t = crate::census::time_op("t_reduce", 0);
    for name in over {
        if x.axis(name).is_none() {
            return err(format!(
                "cannot reduce over `{name}` — this tensor has axes: {}",
                x.axes
                    .iter()
                    .map(|a| a.name.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
    }
    let out_axes: Vec<Axis> = x
        .axes
        .iter()
        .filter(|a| !over.contains(&a.name))
        .cloned()
        .collect();
    let out_strides = strides_of(&out_axes);
    let out_len: usize = out_axes.iter().map(|a| a.size).product();
    let mut data = vec![0.0f32; out_len.max(1)];
    let mut count = 1usize;
    for name in over {
        count *= x.axis(name).map_or(1, |a| a.size);
    }
    if x.on_cuda() {
        return crate::cuda::reduce_cuda(x, over, divide_by_count, op);
    }
    // Walk every input cell once, adding into its output cell. The output
    // stride of every input axis is resolved once; the walk is incremental
    // carries — no division, no lookups in the loop.
    let mut step = vec![0usize; x.axes.len()];
    for (pos, axis) in x.axes.iter().enumerate() {
        if !over.contains(&axis.name) {
            let out_pos = out_axes.iter().position(|a| a.name == axis.name).unwrap();
            step[pos] = out_strides[out_pos];
        }
    }
    let mut out_index = 0usize;
    let mut coords = vec![0usize; x.axes.len()];
    for &value in x.cpu() {
        data[out_index] += value;
        for pos in (0..x.axes.len()).rev() {
            coords[pos] += 1;
            out_index += step[pos];
            if coords[pos] < x.axes[pos].size {
                break;
            }
            coords[pos] = 0;
            out_index -= step[pos] * x.axes[pos].size;
        }
    }
    if divide_by_count && count > 0 {
        for value in &mut data {
            *value /= count as f32;
        }
    }
    let len: usize = out_axes.iter().map(|a| a.size).product();
    data.truncate(len.max(1));
    produced(op, vec![x.clone()], out_axes, data)
}

pub fn sum(x: &Rc<Tensor>, over: &[String]) -> Result<Rc<Tensor>> {
    reduce(
        x,
        over,
        false,
        Op::Sum {
            over: over.to_vec(),
        },
    )
}

pub fn mean(x: &Rc<Tensor>, over: &[String]) -> Result<Rc<Tensor>> {
    reduce(
        x,
        over,
        true,
        Op::Mean {
            over: over.to_vec(),
        },
    )
}

// ---- contraction (dot) ----

/// Contract `a` and `b` over the named axes `over`. Shared names not in `over`
/// are batch dimensions; axes unique to one side pass through. This is named
/// tensor multiplication — matrix multiplication is the special case.
pub fn contract(a: &Rc<Tensor>, b: &Rc<Tensor>, over: &[String]) -> Result<Rc<Tensor>> {
    match (&a.storage, &b.storage) {
        (Storage::Cuda(_), Storage::Cuda(_)) | (Storage::Cpu(_), Storage::Cpu(_)) => {}
        _ => {
            return err(
                "one operand lives on the GPU and the other on the CPU — operations                  never transfer silently (ADR 0017)"
                    .to_string(),
            );
        }
    }
    for name in over {
        let (Some(x), Some(y)) = (a.axis(name), b.axis(name)) else {
            return err(format!(
                "cannot contract over `{name}` — both tensors need that axis"
            ));
        };
        if x.size != y.size {
            return err(format!(
                "these shapes don't fit together: axis `{name}` is {} on one side and {} on the other",
                x.size, y.size
            ));
        }
    }
    // Batch axes: shared names not contracted. Sizes must agree.
    let mut batch = Vec::new();
    for axis in &a.axes {
        if over.contains(&axis.name) {
            continue;
        }
        if let Some(other) = b.axis(&axis.name) {
            if other.size != axis.size {
                return err(format!(
                    "these shapes don't fit together: batch axis `{}` is {} on one side and {} on the other",
                    axis.name, axis.size, other.size
                ));
            }
            batch.push(axis.name.clone());
        }
    }

    // Output axes: a's axes (minus over), then b's axes not already present.
    let mut out_axes: Vec<Axis> = a
        .axes
        .iter()
        .filter(|x| !over.contains(&x.name))
        .cloned()
        .collect();
    for axis in &b.axes {
        if !over.contains(&axis.name) && out_axes.iter().all(|x| x.name != axis.name) {
            out_axes.push(axis.clone());
        }
    }

    // Every contraction — batched or not — is rearranged into contiguous
    // canonical form once, then computed as tight matmul loops.
    contract_general(a, b, over, &out_axes, &batch)
}

/// Every contraction as batched matmul: both operands are rearranged once into
/// contiguous canonical form — a as [batch, a-only, over], b as [batch, over,
/// b-only] — and the computation itself is a tight loop with contiguous inner
/// access. The rearrangements are temporary copies; they never enter the graph,
/// which only ever sees one `Contract` node.
fn contract_general(
    a: &Rc<Tensor>,
    b: &Rc<Tensor>,
    over: &[String],
    out_axes: &[Axis],
    batch: &[String],
) -> Result<Rc<Tensor>> {
    let in_batch = |name: &str| batch.iter().any(|x| x == name);
    let in_over = |name: &str| over.iter().any(|x| x == name);

    // Canonical orders: batch first (in a's order), then the unshared axes,
    // contraction axes last for a and just after batch for b.
    let mut a_canon: Vec<Axis> = Vec::new();
    let mut b_canon: Vec<Axis> = Vec::new();
    for axis in &a.axes {
        if in_batch(&axis.name) {
            a_canon.push(axis.clone());
            b_canon.push(b.axis(&axis.name).unwrap().clone());
        }
    }
    let a_only: Vec<Axis> = a
        .axes
        .iter()
        .filter(|x| !in_batch(&x.name) && !in_over(&x.name))
        .cloned()
        .collect();
    let over_axes: Vec<Axis> = over.iter().map(|n| a.axis(n).unwrap().clone()).collect();
    let b_only: Vec<Axis> = b
        .axes
        .iter()
        .filter(|x| !in_batch(&x.name) && !in_over(&x.name))
        .cloned()
        .collect();
    a_canon.extend(a_only.iter().cloned());
    a_canon.extend(over_axes.iter().cloned());
    b_canon.extend(over.iter().map(|n| b.axis(n).unwrap().clone()));
    b_canon.extend(b_only.iter().cloned());

    let _t = crate::census::time_op("t_contract", 0);
    let a_flat = arrange(a, &a_canon)?;
    let b_flat = arrange(b, &b_canon)?;

    let size_of = |axes: &[Axis]| axes.iter().map(|x| x.size).product::<usize>().max(1);
    let batch_axes: Vec<Axis> = batch.iter().map(|n| a.axis(n).unwrap().clone()).collect();
    let bn = size_of(&batch_axes);
    let m = size_of(&a_only);
    let k = size_of(&over_axes);
    let n = size_of(&b_only);

    // Device path: the canonical flats are already device-resident — the arrange
    // dispatch moved them without a host round-trip — so contraction is one
    // cuBLAS call and a canonical reorder, all on-device. The node is Contract,
    // exactly as below: backward never learns which hardware did the math.
    let canon_axes: Vec<Axis> = batch_axes
        .iter()
        .chain(a_only.iter())
        .chain(b_only.iter())
        .cloned()
        .collect();

    if a_flat.on_cuda() && b_flat.on_cuda() {
        let canon_buf = crate::cuda::sgemm_canonical(&a_flat, &b_flat, bn, m, k, n)?;
        // The canonical product reorders into the output axis order on-device —
        // the same gather as the CPU path, never through the host — and the
        // identity case moves no data at all, mirroring the CPU fast path.
        let out_buf = if canon_axes == out_axes {
            canon_buf
        } else {
            let canon_tensor = Tensor::raw_cuda(canon_axes, canon_buf);
            crate::cuda::arrange_cuda_buffer(&canon_tensor, out_axes)?
        };
        return crate::produced_cuda(
            Op::Contract {
                over: over.to_vec(),
            },
            vec![a.clone(), b.clone()],
            out_axes.to_vec(),
            out_buf,
            crate::CudaScan::Scan,
        );
    }

    // Canonical output layout [batch, a-only, b-only]: the inner loop is a
    // rank-1 update — contiguous in the b-only dimension for both the b reads
    // and the output writes. The slice-zip form lets LLVM drop every bounds
    // check and vectorize the inner loop; parallelizing across ni never
    // reorders any output element's own accumulation over ki, so the result
    // is bit-for-bit identical to the scalar walk. GALVA_SCALAR_MATMUL=1
    // selects the original indexing form — kept for honest same-binary A/B
    // measurement, because build-to-build layout noise on the dev machine
    // swings timings far beyond this kernel's effect.
    let scalar_loops = scalar_matmul();
    let mut canon_data = vec![0.0f32; bn * m * n];
    // Rows are independent output elements: row r reads its own slice of
    // a_flat and writes its own slice of the output, and within a row the
    // accumulation over ki keeps its exact sequential order. Splitting rows
    // across threads therefore cannot change one bit of the result —
    // scheduling freedom never reaches the arithmetic. Below the cutoff the
    // dispatch cost would exceed the gain, so small contractions stay on
    // the calling thread.
    let rows = bn * m;
    let parallel = !scalar_loops
        && !sequential_matmul()
        && rows >= 2
        && (rows * k * n) >= parallel_matmul_cutoff();
    matmul_rows(
        a_flat.cpu(),
        b_flat.cpu(),
        &mut canon_data,
        bn,
        m,
        k,
        n,
        parallel,
        scalar_loops,
    );

    // Rearrange the canonical result into the contracted axis order — one more
    // temporary copy, then the single node the graph is supposed to see.
    // When the canonical layout already is the requested output order — the
    // common case, [batch, a-only, b-only] with no reordering — the data moves
    // straight into the output tensor. The detour through arrange used to
    // copy every contraction output a second time: never materialize a no-op.
    if canon_axes == out_axes {
        return produced(
            Op::Contract {
                over: over.to_vec(),
            },
            vec![a.clone(), b.clone()],
            out_axes.to_vec(),
            canon_data,
        );
    }
    let canon_tensor = Tensor::raw(canon_axes, canon_data)?;
    let ordered = arrange(&canon_tensor, out_axes)?;
    produced(
        Op::Contract {
            over: over.to_vec(),
        },
        vec![a.clone(), b.clone()],
        out_axes.to_vec(),
        ordered.cpu().to_vec(),
    )
}

// ---- softmax ----

pub fn softmax(x: &Rc<Tensor>, over: &str) -> Result<Rc<Tensor>> {
    let _t = crate::census::time_op("t_softmax", 0);
    let Some(axis) = x.axis(over) else {
        return err(format!(
            "cannot softmax over `{over}` — this tensor has no such axis"
        ));
    };
    if x.on_cuda() {
        return crate::cuda::softmax_cuda(x, over);
    }
    let pos = x.axis_index(over).unwrap();
    let strides = x.strides();
    let stride = strides[pos];
    let size = axis.size;
    let mut data = vec![0.0f32; x.cpu().len()];
    // For each fiber along the axis: subtract the max, exponentiate, normalize.
    let outer: usize = x.axes[..pos].iter().map(|a| a.size).product();
    let inner: usize = x.axes[pos + 1..].iter().map(|a| a.size).product();
    for o in 0..outer {
        for i in 0..inner {
            let base = o * size * inner + i;
            let mut max = f32::NEG_INFINITY;
            for k in 0..size {
                max = max.max(x.cpu()[base + k * inner]);
            }
            let mut total = 0.0f32;
            for k in 0..size {
                let e = (x.cpu()[base + k * inner] - max).exp();
                data[base + k * inner] = e;
                total += e;
            }
            for k in 0..size {
                data[base + k * inner] /= total;
            }
        }
        let _ = stride;
    }
    produced(
        Op::Softmax {
            over: over.to_string(),
        },
        vec![x.clone()],
        x.axes.clone(),
        data,
    )
}

// ---- cross-entropy ----

/// Fused softmax cross-entropy: `logits` has an axis of class scores, `targets`
/// holds integer class ids with the same axes minus the class axis. Returns the
/// mean loss over all non-class axes as a scalar.
pub fn cross_entropy(
    logits: &Rc<Tensor>,
    targets: &Rc<Tensor>,
    classes: &str,
) -> Result<Rc<Tensor>> {
    let Some(axis) = logits.axis(classes) else {
        return err(format!(
            "cross-entropy needs a `{classes}` axis in the logits"
        ));
    };
    // Targets must have exactly the logits' axes minus the class axis.
    let expect: Vec<Axis> = logits
        .axes
        .iter()
        .filter(|a| a.name != classes)
        .cloned()
        .collect();
    if targets.axes != expect {
        return err(format!(
            "targets should have axes {} but has {}",
            expect
                .iter()
                .map(|a| format!("{} {}", a.name, a.size))
                .collect::<Vec<_>>()
                .join(" × "),
            targets.shape_words()
        ));
    }
    let size = axis.size;
    let pos = logits.axis_index(classes).unwrap();
    if logits.on_cuda() {
        return crate::cuda::cross_entropy_cuda(logits, targets, pos);
    }
    let inner: usize = logits.axes[pos + 1..].iter().map(|a| a.size).product();
    let outer: usize = logits.axes[..pos].iter().map(|a| a.size).product();
    let cells = outer * inner;
    for cell in 0..cells {
        let target = targets.cpu()[cell] as usize;
        if target >= size {
            return err(format!(
                "target class {target} does not exist — the `{classes}` axis has {size} classes"
            ));
        }
    }
    let mut loss = 0.0f32;
    for cell in 0..cells {
        let o = cell / inner;
        let i = cell % inner;
        let base = o * size * inner + i;
        let mut max = f32::NEG_INFINITY;
        for k in 0..size {
            max = max.max(logits.cpu()[base + k * inner]);
        }
        let mut sum_exp = 0.0f32;
        for k in 0..size {
            sum_exp += (logits.cpu()[base + k * inner] - max).exp();
        }
        let target = targets.cpu()[cell] as usize;
        loss += -(logits.cpu()[base + target * inner] - max) + sum_exp.ln();
    }
    let mean = loss / cells as f32;
    produced(
        Op::CrossEntropy {
            classes: classes.to_string(),
        },
        vec![logits.clone(), targets.clone()],
        Vec::new(),
        vec![mean],
    )
}

/// Take `len` consecutive entries along one axis, starting at `start` —
/// how training loops carve batches out of a dataset.
pub fn narrow(x: &Rc<Tensor>, over: &str, start: usize, len: usize) -> Result<Rc<Tensor>> {
    let Some(pos) = x.axis_index(over) else {
        return err(format!(
            "no axis named `{over}` — shape is {}",
            x.shape_words()
        ));
    };
    let size = x.axes[pos].size;
    if start + len > size {
        return err(format!(
            "narrow({over}: {start}..{}) is outside the axis of size {size}",
            start + len
        ));
    }
    if x.on_cuda() {
        return crate::cuda::narrow_cuda(x, pos, start, len);
    }
    let inner: usize = x.axes[pos + 1..].iter().map(|a| a.size).product();
    let outer: usize = x.axes[..pos].iter().map(|a| a.size).product();
    let mut data = Vec::with_capacity(outer * len * inner);
    for o in 0..outer {
        let base = o * size * inner + start * inner;
        data.extend_from_slice(&x.cpu()[base..base + len * inner]);
    }
    let mut axes = x.axes.clone();
    axes[pos] = Axis::new(over, len);
    produced(
        Op::Narrow {
            over: over.to_string(),
            start,
            len,
        },
        vec![x.clone()],
        axes,
        data,
    )
}

/// Gather rows along one axis by integer indices — embedding lookups and batch
/// construction share this single primitive. The indices' axes take the place
/// of the gathered axis: `x[a…, over, b…]` with indices `[i…]` gives
/// `[a…, i…, b…]`.
pub fn gather(x: &Rc<Tensor>, indices: &Rc<Tensor>, over: &str) -> Result<Rc<Tensor>> {
    let Some(pos) = x.axis_index(over) else {
        return err(format!(
            "no axis named `{over}` — shape is {}",
            x.shape_words()
        ));
    };
    let size = x.axes[pos].size;
    let inner: usize = x.axes[pos + 1..].iter().map(|a| a.size).product();
    let outer: usize = x.axes[..pos].iter().map(|a| a.size).product();
    if x.on_cuda() {
        return crate::cuda::gather_cuda(x, indices, pos);
    }
    let idx_count = indices.len();
    for (j, raw) in indices.cpu().iter().enumerate() {
        let idx = *raw;
        if idx < 0.0 || idx as usize >= size || idx.fract() != 0.0 {
            return err(format!(
                "gather index {} at position {} is outside `{over}` of size {}",
                idx, j, size
            ));
        }
    }
    let mut data = Vec::with_capacity(outer * idx_count * inner);
    for o in 0..outer {
        for j in 0..idx_count {
            let idx = indices.cpu()[j] as usize;
            let base = (o * size + idx) * inner;
            data.extend_from_slice(&x.cpu()[base..base + inner]);
        }
    }
    let mut axes: Vec<Axis> = x.axes[..pos].to_vec();
    axes.extend(indices.axes.iter().cloned());
    axes.extend(x.axes[pos + 1..].iter().cloned());
    produced(
        Op::Gather {
            over: over.to_string(),
        },
        vec![x.clone(), indices.clone()],
        axes,
        data,
    )
}

/// Split one axis into several, preserving order — `[batch, tokens, dim]` with
/// `dim = heads × headDim` becomes `[batch, tokens, heads, headDim]`. The data
/// does not move; only the shape's meaning changes.
pub fn split_axis(x: &Rc<Tensor>, axis: &str, into: Vec<Axis>) -> Result<Rc<Tensor>> {
    let Some(pos) = x.axis_index(axis) else {
        return err(format!(
            "no axis named `{axis}` — shape is {}",
            x.shape_words()
        ));
    };
    let size = x.axes[pos].size;
    let product: usize = into.iter().map(|a| a.size).product();
    if product != size {
        return err(format!(
            "cannot split `{axis}` of size {size} into {} — the sizes multiply to {}",
            into.iter()
                .map(|a| format!("{} {}", a.name, a.size))
                .collect::<Vec<_>>()
                .join(" × "),
            product
        ));
    }
    if x.on_cuda() {
        return crate::cuda::split_axis_cuda(x, into, pos);
    }
    let mut axes: Vec<Axis> = x.axes[..pos].to_vec();
    axes.extend(into.iter().cloned());
    axes.extend(x.axes[pos + 1..].iter().cloned());
    produced(
        Op::Split {
            axis: axis.to_string(),
            into,
        },
        vec![x.clone()],
        axes,
        x.cpu().to_vec(),
    )
}

/// The index of the largest value along an axis — how generation picks a token.
/// Produces integer-valued positions; no gradient flows through a choice.
pub fn argmax(x: &Rc<Tensor>, over: &str) -> Result<Rc<Tensor>> {
    let Some(pos) = x.axis_index(over) else {
        return err(format!(
            "no axis named `{over}` — shape is {}",
            x.shape_words()
        ));
    };
    let size = x.axes[pos].size;
    if x.on_cuda() {
        return crate::cuda::argmax_cuda(x, pos);
    }
    let inner: usize = x.axes[pos + 1..].iter().map(|a| a.size).product();
    let outer: usize = x.axes[..pos].iter().map(|a| a.size).product();
    let cells = outer * inner;
    let mut data = vec![0.0f32; cells];
    for cell in 0..cells {
        let o = cell / inner;
        let i = cell % inner;
        let base = (o * size) * inner + i;
        let mut best = 0usize;
        let mut bestv = f32::NEG_INFINITY;
        for c in 0..size {
            let v = x.cpu()[base + c * inner];
            if v > bestv {
                bestv = v;
                best = c;
            }
        }
        data[cell] = best as f32;
    }
    let axes: Vec<Axis> = x.axes.iter().filter(|a| a.name != over).cloned().collect();
    produced(
        Op::Argmax {
            over: over.to_string(),
        },
        vec![x.clone()],
        axes,
        data,
    )
}

/// Positions `0, 1, 2, …` along a fresh axis — index arithmetic in the open,
/// the Galva way to build windows: `iota(batch) * tokens + iota(tokens)`.
pub fn iota(axis: Axis) -> Result<Rc<Tensor>> {
    let mut data = crate::host_vec(axis.size)?;
    for i in 0..axis.size {
        data.push(i as f32);
    }
    Tensor::from_data(vec![axis], data)
}

/// An additive causal mask: zeros on and below the diagonal, a large negative
/// above — added to attention scores so a position can only look back.
/// Axes are `[tokens, keys]`; broadcasting spreads it over batch and heads.
pub fn causal_mask(tokens: usize, keys: usize) -> Result<Rc<Tensor>> {
    let len = tokens.checked_mul(keys).ok_or_else(|| {
        crate::TensorError(format!(
            "a causal mask of {tokens} × {keys} describes more values than this machine can count"
        ))
    })?;
    let mut data = crate::host_vec(len)?;
    data.resize(len, 0.0);
    for t in 0..tokens {
        for k in 0..keys {
            if k > t {
                data[t * keys + k] = -1.0e9;
            }
        }
    }
    Tensor::from_data(
        vec![Axis::new("tokens", tokens), Axis::new("keys", keys)],
        data,
    )
}

/// The canonical-layout multiply-accumulate core, shared by the sequential
/// and row-parallel forms. Extracted as one function so the bit-identity of
/// the two forms is testable directly rather than assumed: every output
/// element is accumulated by exactly one worker, in its exact sequential
/// order over ki, whichever form walks it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_rows(
    a_data: &[f32],
    b_data: &[f32],
    canon_data: &mut [f32],
    bn: usize,
    m: usize,
    k: usize,
    n: usize,
    parallel: bool,
    scalar_indexing: bool,
) {
    let rows = bn * m;
    if parallel {
        use rayon::prelude::*;
        // Only the plain data slices cross into the pool — `Rc<Tensor>` is
        // single-threaded by design, and `&[f32]` is all the rows ever read.
        // One contiguous block of rows per worker — a task per row would
        // cost more in scheduling than the rows compute. Chunk boundaries
        // change nothing bitwise: every output element is still accumulated
        // by exactly one worker, in its exact sequential order.
        let workers = rayon::current_num_threads().min(rows).max(1);
        let rows_per_worker = rows.div_ceil(workers);
        canon_data
            .par_chunks_mut(n * rows_per_worker)
            .enumerate()
            .for_each(|(block, out_block)| {
                let first_row = block * rows_per_worker;
                for (i, out_slice) in out_block.chunks_mut(n).enumerate() {
                    let r = first_row + i;
                    let bi = r / m;
                    let a_row = r * k;
                    for ki in 0..k {
                        let av = a_data[a_row + ki];
                        if av == 0.0 {
                            continue;
                        }
                        let b_row = (bi * k + ki) * n;
                        let b_slice = &b_data[b_row..b_row + n];
                        for (o, &bv) in out_slice.iter_mut().zip(b_slice.iter()) {
                            *o += av * bv;
                        }
                    }
                }
            });
        return;
    }
    for bi in 0..bn {
        for mi in 0..m {
            let a_row = (bi * m + mi) * k;
            let out_row = (bi * m + mi) * n;
            for ki in 0..k {
                let av = a_data[a_row + ki];
                if av == 0.0 {
                    continue;
                }
                let b_row = (bi * k + ki) * n;
                if scalar_indexing {
                    for ni in 0..n {
                        canon_data[out_row + ni] += av * b_data[b_row + ni];
                    }
                } else {
                    let out_slice = &mut canon_data[out_row..out_row + n];
                    let b_slice = &b_data[b_row..b_row + n];
                    for (o, &bv) in out_slice.iter_mut().zip(b_slice.iter()) {
                        *o += av * bv;
                    }
                }
            }
        }
    }
}

fn scalar_matmul() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("GALVA_SCALAR_MATMUL").is_ok())
}

/// GALVA_SEQ_MATMUL=1 forces the single-threaded vectorized path — the
/// honest same-binary A/B lever for the parallel row split, mirroring
/// GALVA_SCALAR_MATMUL for the indexing form.
fn sequential_matmul() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("GALVA_SEQ_MATMUL").is_ok())
}

/// Total multiply-accumulates below which a contraction stays on the calling
/// thread — thread dispatch costs microseconds, so small matmuls lose more
/// than they gain. Measured on the dev machine of record, same-binary A/B:
/// at 128^3 MACs the split is a wash, at 256^3 the parallel form wins 1.8x,
/// at 512^3 it wins 2.1x; the standing tiny-gpt workload's largest contracts
/// are a hundred times below the wash point, which is exactly why the
/// cutoff must be honest rather than eager. 2^22 sits safely above the wash.
fn parallel_matmul_cutoff() -> usize {
    1 << 22
}

// ---- convolution: sliding contraction over named axes (ADR 0010) ----

/// Sliding contraction: `w`'s window axes share the names of the spatial axes
/// of `x` they travel along; `over` is contracted completely; leading axes of
/// `x` the kernel never mentions pass through as batch. Rank-generic — conv1d
/// and conv2d are the same motion with one or two sliding pairs.
pub fn conv(
    x: &Rc<Tensor>,
    w: &Rc<Tensor>,
    over: &str,
    stride: usize,
    dilation: usize,
    pads: &[(usize, usize)],
) -> Result<Rc<Tensor>> {
    // `pads` pairs (before, after) in the order the sliding axes appear in the
    // kernel — asymmetric padding is what `padding: same` needs for even
    // kernels and mixed window shapes (ADR 0010).
    if stride == 0 {
        return err("convolution stride cannot be zero");
    }
    if dilation == 0 {
        return err("convolution dilation cannot be zero");
    }
    let xc = x
        .axis_index(over)
        .ok_or_else(|| TensorError(format!("the input has no `{over}` axis to contract")))?;
    let wc = w
        .axis_index(over)
        .ok_or_else(|| TensorError(format!("the kernel has no `{over}` axis to contract")))?;
    if x.axes[xc].size != w.axes[wc].size {
        return err(format!(
            "these shapes don't fit together: axis `{over}` is {} on one side and {} on the other",
            x.axes[xc].size, w.axes[wc].size
        ));
    }

    // Kernel axes: `over` contracts, axes the input shares slide, exactly one
    // axis foreign to the input is the output-channel axis.
    let mut slide: Vec<(usize, usize)> = Vec::new(); // (w axis pos, x axis pos)
    let mut out_pos: Option<usize> = None;
    for (wi, axis) in w.axes.iter().enumerate() {
        if wi == wc {
            continue;
        }
        match x.axis_index(&axis.name) {
            Some(xi) => {
                let slide_i = slide.len();
                let (before, after) = pads.get(slide_i).copied().unwrap_or((0, 0));
                let span = (axis.size - 1) * dilation + 1;
                if span > x.axes[xi].size + before + after {
                    return err(format!(
                        "the kernel window `{}` spans {} positions but the input axis is only {} (+ {} padding)",
                        axis.name,
                        span,
                        x.axes[xi].size,
                        before + after
                    ));
                }
                slide.push((wi, xi));
            }
            None => {
                if let Some(existing) = out_pos {
                    return err(format!(
                        "the kernel has two axes the input does not share — `{}` is the output axis, so what is `{}`? Every kernel axis must be the contraction, a sliding pair, or the output",
                        w.axes[existing].name, axis.name
                    ));
                }
                out_pos = Some(wi);
            }
        }
    }
    let out_wpos = out_pos.ok_or_else(|| {
        TensorError("the kernel brings no new axis — one axis must be the output channels".into())
    })?;
    if slide.is_empty() {
        return err(
            "nothing slides — a convolution needs the kernel window axes to share the input spatial axes' names",
        );
    }
    for (_, xi) in &slide {
        if *xi == xc {
            return err(format!(
                "`{over}` cannot be both the contraction and a sliding axis"
            ));
        }
    }

    // Batch axes: input axes that are neither the contraction nor sliding.
    let batch_xpos: Vec<usize> = (0..x.axes.len())
        .filter(|xi| *xi != xc && !slide.iter().any(|(_, s)| s == xi))
        .collect();

    // Output sizes along sliding axes — spec §6.4: floor((n + 2p − k) / s) + 1.
    let pad_of = |i: usize| pads.get(i).copied().unwrap_or((0, 0));
    let out_sizes: Vec<usize> = slide
        .iter()
        .enumerate()
        .map(|(i, (wi, xi))| {
            let (before, after) = pad_of(i);
            let span = (w.axes[*wi].size - 1) * dilation + 1;
            (x.axes[*xi].size + before + after - span) / stride + 1
        })
        .collect();

    let x_strides = strides_of(&x.axes);
    let w_strides = strides_of(&w.axes);

    let mut out_axes: Vec<Axis> = batch_xpos.iter().map(|xi| x.axes[*xi].clone()).collect();
    out_axes.push(w.axes[out_wpos].clone());
    for ((wi, xi), size) in slide.iter().zip(&out_sizes) {
        let _ = wi;
        out_axes.push(Axis::new(x.axes[*xi].name.clone(), *size));
    }

    let n_batch: usize = batch_xpos.iter().map(|xi| x.axes[*xi].size).product();
    let n_out = w.axes[out_wpos].size;
    let n_chan = x.axes[xc].size;
    let n_spatial: usize = out_sizes.iter().product();
    let win_sizes: Vec<usize> = slide.iter().map(|(wi, _)| w.axes[*wi].size).collect();
    let n_win: usize = win_sizes.iter().product();

    // The honest device crossing (SPEC §9, transition state): convolutions
    // compute on the host today — the sliding-window kernel belongs to the
    // vision milestone, not the transformer's. Device-resident operands are
    // copied down, the arithmetic runs bit-for-bit as it always has, and the
    // output returns to the operands' device, so a tensor still lives where
    // it was created and programs mean the same on every machine. Vision
    // training at scale pins `--device cpu` until M10 — the roundtrips are
    // documented, never hidden.
    if x.on_cuda() != w.on_cuda() {
        return err(
            "one operand lives on the GPU and the other on the CPU — operations              never transfer silently. Move data explicitly with `device`"
                .to_string(),
        );
    }
    let cross = x.on_cuda();
    let x_host;
    let w_host;
    let (xd, wd): (&[f32], &[f32]) = if cross {
        x_host = x.host_copy()?;
        w_host = w.host_copy()?;
        (&x_host, &w_host)
    } else {
        (x.cpu(), w.cpu())
    };

    let mut data = vec![0.0f32; n_batch * n_out * n_spatial];
    for b in 0..n_batch {
        // Decompose the batch counter into input batch positions.
        let mut b_pos = vec![0usize; batch_xpos.len()];
        let mut rem = b;
        for i in (0..batch_xpos.len()).rev() {
            let sz = x.axes[batch_xpos[i]].size;
            b_pos[i] = rem % sz;
            rem /= sz;
        }
        let x_batch_offset: usize = batch_xpos
            .iter()
            .zip(&b_pos)
            .map(|(xi, p)| p * x_strides[*xi])
            .sum();

        for oc in 0..n_out {
            let w_out_offset = oc * w_strides[out_wpos];
            for sp in 0..n_spatial {
                // Decompose the spatial output position per sliding axis.
                let mut spos = vec![0usize; slide.len()];
                let mut rem = sp;
                for i in (0..slide.len()).rev() {
                    spos[i] = rem % out_sizes[i];
                    rem /= out_sizes[i];
                }
                let mut acc = 0.0f32;
                for c in 0..n_chan {
                    let x_c = x_batch_offset + c * x_strides[xc];
                    let w_c = w_out_offset + c * w_strides[wc];
                    for k in 0..n_win {
                        // Window multi-index → input positions; out-of-range is
                        // zero padding and contributes nothing.
                        let mut krem = k;
                        let mut x_off = x_c;
                        let mut w_off = w_c;
                        let mut inside = true;
                        for i in (0..slide.len()).rev() {
                            let ki = krem % win_sizes[i];
                            krem /= win_sizes[i];
                            let pos = spos[i] * stride + ki * dilation;
                            let (before, _) = pad_of(i);
                            if pos < before || pos >= before + x.axes[slide[i].1].size {
                                inside = false;
                                break;
                            }
                            x_off += (pos - before) * x_strides[slide[i].1];
                            w_off += ki * w_strides[slide[i].0];
                        }
                        if inside {
                            acc += xd[x_off] * wd[w_off];
                        }
                    }
                }
                data[(b * n_out + oc) * n_spatial + sp] = acc;
            }
        }
    }

    let op = Op::Conv {
        over: over.to_string(),
        stride,
        dilation,
        pads: pads.to_vec(),
    };
    let inputs = vec![x.clone(), w.clone()];
    if cross {
        // Back to the operands' device — residency is preserved end to end.
        let device = match (&x.storage, &w.storage) {
            (Storage::Cuda(b), _) => b.device(),
            (_, Storage::Cuda(b)) => b.device(),
            _ => return err("conv crossing without a device operand — engine bug".to_string()),
        };
        let bytes: Vec<u8> = data.iter().flat_map(|f| f.to_le_bytes()).collect();
        let buf = crate::cuda::alloc_f32(&device, data.len())?;
        if !bytes.is_empty() {
            buf.copy_from_host(&bytes).map_err(|e| {
                TensorError(format!("returning the convolution to the GPU failed — {e}"))
            })?;
        }
        // The crossing is measured, never hidden: the census shows it beside
        // the conv itself, so a vision run reports exactly what residency cost.
        crate::census::tick("conv_host_crossing", data.len());
        crate::produced_cuda(op, inputs, out_axes, buf, crate::CudaScan::Scan)
    } else {
        produced(op, inputs, out_axes, data)
    }
}

/// `upsample(x, over, factor)` — nearest-neighbour repetition along the
/// named axis: every position repeated `factor` times, output `size × factor`.
/// The decoder half of the codec spine (ADR 0026) — paired with a smoothing
/// convolution it is the anti-aliasing-friendly decoder primitive.
pub fn upsample(x: &Rc<Tensor>, over: &str, factor: usize) -> Result<Rc<Tensor>> {
    if factor == 0 {
        return err("upsample factor cannot be zero");
    }
    let xi = x
        .axis_index(over)
        .ok_or_else(|| TensorError(format!("the tensor has no `{over}` axis to upsample")))?;
    let mut out_axes = x.axes.clone();
    let n = x.axes[xi].size;
    out_axes[xi] = Axis::new(x.axes[xi].name.clone(), n * factor);
    let strides = strides_of(&x.axes);
    // Device-resident input comes down as an exact copy — replication is data
    // movement — and the output returns to the operand's device, residency
    // preserved, the crossing counted in the census like the convolution's.
    let cross = x.on_cuda();
    let x_host;
    let xd: &[f32] = if cross {
        x_host = x.host_copy()?;
        &x_host
    } else {
        x.cpu()
    };
    let mut data = vec![0.0f32; xd.len() * factor];
    // Every output position reads the input at position/factor along `over`.
    for (out_idx, slot) in data.iter_mut().enumerate() {
        let mut rem = out_idx;
        let mut x_off = 0usize;
        for a in (0..x.axes.len()).rev() {
            let os = out_axes[a].size;
            let pos = rem % os;
            rem /= os;
            let in_pos = if a == xi { pos / factor } else { pos };
            x_off += in_pos * strides[a];
        }
        *slot = xd[x_off];
    }
    let op = Op::Upsample {
        over: over.to_string(),
        factor,
    };
    let inputs = vec![x.clone()];
    if cross {
        let crate::Storage::Cuda(buf) = &x.storage else {
            return err("upsample crossing without a device operand — engine bug".to_string());
        };
        let device = buf.device();
        let bytes: Vec<u8> = data.iter().flat_map(|f| f.to_le_bytes()).collect();
        let out_buf = crate::cuda::alloc_f32(&device, data.len())?;
        if !bytes.is_empty() {
            out_buf.copy_from_host(&bytes).map_err(|e| {
                TensorError(format!("returning the upsample to the GPU failed — {e}"))
            })?;
        }
        crate::census::tick("upsample_host_crossing", data.len());
        crate::produced_cuda(op, inputs, out_axes, out_buf, crate::CudaScan::Scan)
    } else {
        produced(op, inputs, out_axes, data)
    }
}

// ---- concat: join two tensors along a named axis ----

/// `concat(x, y, over)` — the axis exists in both; every other axis must match
/// by name and size, and both sides present their axes in the same order
/// (the error says so in plain words — `arrange` first when they differ).
pub fn concat(x: &Rc<Tensor>, y: &Rc<Tensor>, over: &str) -> Result<Rc<Tensor>> {
    let xo = x.axis_index(over).ok_or_else(|| {
        TensorError(format!(
            "no axis named `{over}` on the left — shape is {}",
            x.shape_words()
        ))
    })?;
    let yo = y.axis_index(over).ok_or_else(|| {
        TensorError(format!(
            "no axis named `{over}` on the right — shape is {}",
            y.shape_words()
        ))
    })?;
    if xo != yo {
        return err(format!(
            "concat needs both sides in the same axis order — `{over}` sits in different positions; arrange one side first"
        ));
    }
    for (xi, axis) in x.axes.iter().enumerate() {
        if axis.name == over {
            continue;
        }
        if xi >= y.axes.len() || y.axes[xi].name != axis.name || y.axes[xi].size != axis.size {
            return err(format!(
                "concat joins along `{over}` — every other axis must match in name, size and order; `{}` does not",
                axis.name
            ));
        }
    }
    if x.axes.len() != y.axes.len() {
        return err("concat needs the same number of axes on both sides");
    }

    if x.on_cuda() || y.on_cuda() {
        return crate::cuda::concat_cuda(x, y, xo, over);
    }
    let xs = x.axes[xo].size;
    let ys = y.axes[yo].size;
    let inner: usize = x.axes[xo + 1..].iter().map(|a| a.size).product();
    let outer: usize = x.axes[..xo].iter().map(|a| a.size).product();

    let mut out_axes = x.axes.clone();
    out_axes[xo] = Axis::new(over, xs + ys);
    let mut data = Vec::with_capacity(outer * (xs + ys) * inner);
    for o in 0..outer {
        data.extend_from_slice(&x.cpu()[o * xs * inner..(o + 1) * xs * inner]);
        data.extend_from_slice(&y.cpu()[o * ys * inner..(o + 1) * ys * inner]);
    }
    produced(
        Op::Concat {
            over: over.to_string(),
            left: xs,
        },
        vec![x.clone(), y.clone()],
        out_axes,
        data,
    )
}

/// `spectrogram(x, window, hop)` — the sliding-window magnitude spectrum of
/// SPEC §6.5.1. `window` samples travel along `time` in steps of `hop`; each
/// window is Hann-tapered, transformed by a radix-2 FFT, and reduced to the
/// magnitudes of its first `window/2` bins on a new `freq` axis. Deterministic
/// — no randomness anywhere in the pipeline.
pub fn spectrogram(x: &Rc<Tensor>, window: usize, hop: usize) -> Result<Rc<Tensor>> {
    let Some(t_idx) = x.axis_index("time") else {
        return err("spectrogram needs a `time` axis — the samples must be named");
    };
    if window == 0 || !window.is_power_of_two() {
        return err("spectrogram's `window` must be a power of two — the FFT needs it");
    }
    if hop == 0 {
        return err("spectrogram's `hop` must be positive");
    }
    let t_size = x.axes[t_idx].size;
    if t_size < window {
        return err(format!(
            "spectrogram's `window` ({window}) is longer than `time` ({t_size})"
        ));
    }
    let frames = (t_size - window) / hop + 1;
    let freq = window / 2;

    // Layout: iterate over every combination of the non-time axes (the batch
    // part) and every frame; for each, `freq` contiguous magnitudes.
    let strides = x.strides();
    let t_stride = strides[t_idx];
    // host_copy, not cpu() — the op must see the values wherever they live.
    let data = x.host_copy()?;
    // Reorder: [non-time axes in input order] — walk all index tuples.
    let outer: Vec<usize> = (0..x.rank()).filter(|&a| a != t_idx).collect();
    let outer_sizes: Vec<usize> = outer.iter().map(|&a| x.axes[a].size).collect();
    let outer_total: usize = outer_sizes.iter().product();

    let hann: Vec<f64> = (0..window)
        .map(|n| {
            0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / (window - 1).max(1) as f64).cos()
        })
        .collect();
    let mut re = vec![0.0f64; window];
    let mut im = vec![0.0f64; window];

    let mut out = Vec::with_capacity(outer_total * frames * freq);
    let mut coords = vec![0usize; outer.len()];
    for _ in 0..outer_total {
        let mut base = 0usize;
        for (d, &c) in coords.iter().enumerate() {
            base += c * strides[outer[d]];
        }
        for f in 0..frames {
            for n in 0..window {
                re[n] = data[base + (f * hop + n) * t_stride] as f64 * hann[n];
                im[n] = 0.0;
            }
            fft_in_place(&mut re, &mut im);
            for k in 0..freq {
                out.push(re[k].hypot(im[k]) as f32);
            }
        }
        // next tuple, rightmost axis fastest
        for d in (0..outer.len()).rev() {
            coords[d] += 1;
            if coords[d] < outer_sizes[d] {
                break;
            }
            coords[d] = 0;
        }
    }

    let mut axes: Vec<Axis> = x
        .axes
        .iter()
        .map(|a| {
            if a.name == "time" {
                Axis::new("time", frames)
            } else {
                a.clone()
            }
        })
        .collect();
    axes.push(Axis::new("freq", freq));
    Tensor::from_data(axes, out)
}

/// Iterative radix-2 Cooley–Tukey, in place. `re`/`im` hold a power-of-two
/// complex signal; on return they hold its DFT (unnormalized, e^{-i} kernel).
fn fft_in_place(re: &mut [f64], im: &mut [f64]) {
    fft_in_place_impl(re, im)
}

/// The pub(crate) wrapper backward uses — one implementation, no copy.
pub(crate) fn fft_in_place_pub(re: &mut [f64], im: &mut [f64]) {
    fft_in_place_impl(re, im)
}

fn fft_in_place_impl(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    // bit-reversal permutation
    let bits = n.trailing_zeros();
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - bits);
        if j > i {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let ang = -2.0 * std::f64::consts::PI / len as f64;
        let (wr, wi) = (ang.cos(), ang.sin());
        let half = len / 2;
        for start in (0..n).step_by(len) {
            let (mut cr, mut ci) = (1.0f64, 0.0f64);
            for k in 0..half {
                let (a, b) = (start + k, start + k + half);
                let (tr, ti) = (re[b] * cr - im[b] * ci, re[b] * ci + im[b] * cr);
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
                (cr, ci) = (cr * wr - ci * wi, cr * wi + ci * wr);
            }
        }
        len *= 2;
    }
}

/// The triangular mel filterbank of SPEC §6.5.1 / ADR 0027 — librosa/Slaney:
/// `mel(f) = 2595·log10(1 + f/700)`, `bands + 2` points equally spaced in mel
/// between 0 and `rate/2`, triangles normalized by `2 / (f_{b+1} − f_{b−1})`
/// in Hz. Returns row-major `[bands][freq]` where `freq = window/2` bins span
/// `k·rate/window` for `k` in `0..window/2`.
pub(crate) fn mel_filterbank(window: usize, bands: usize, rate: f64) -> Vec<f64> {
    let freq = window / 2;
    let mel_of = |f: f64| 2595.0 * (1.0 + f / 700.0).log10();
    let hz_of = |m: f64| 700.0 * (10f64.powf(m / 2595.0) - 1.0);
    let hi = mel_of(rate / 2.0);
    let points: Vec<f64> = (0..bands + 2)
        .map(|i| hz_of(hi * i as f64 / (bands + 1) as f64))
        .collect();
    let mut fb = vec![0.0f64; bands * freq];
    for b in 0..bands {
        let (lo, mid, hi) = (points[b], points[b + 1], points[b + 2]);
        let norm = 2.0 / (hi - lo).max(1e-12);
        for k in 0..freq {
            let f = k as f64 * rate / window as f64;
            let up = (f - lo) / (mid - lo).max(1e-12);
            let down = (hi - f) / (hi - mid).max(1e-12);
            fb[b * freq + k] = norm * up.min(down).max(0.0);
        }
    }
    fb
}

/// `melSpectrogram(x, window, hop, bands, rate)` — SPEC §6.5.1, ADR 0027: the
/// sliding-window power spectrum contracted into triangular mel filters.
/// Differentiable end to end — the codec literature's reconstruction loss
/// surface. `rate` is the sample rate in Hz: mel is a physical scale.
pub fn mel_spectrogram(
    x: &Rc<Tensor>,
    window: usize,
    hop: usize,
    bands: usize,
    rate: f64,
) -> Result<Rc<Tensor>> {
    let Some(t_idx) = x.axis_index("time") else {
        return err("melSpectrogram needs a `time` axis — the samples must be named");
    };
    if window == 0 || !window.is_power_of_two() {
        return err("melSpectrogram's `window` must be a power of two — the FFT needs it");
    }
    if hop == 0 {
        return err("melSpectrogram's `hop` must be positive");
    }
    if bands == 0 {
        return err("melSpectrogram's `bands` must be positive");
    }
    if rate <= 0.0 || rate.is_nan() {
        return err("melSpectrogram needs `rate:` — the sample rate in Hz; mel is a physical scale");
    }
    let t_size = x.axes[t_idx].size;
    if t_size < window {
        return err(format!(
            "melSpectrogram's `window` ({window}) is longer than `time` ({t_size})"
        ));
    }
    let frames = (t_size - window) / hop + 1;
    let freq = window / 2;
    let fb = mel_filterbank(window, bands, rate);

    let strides = x.strides();
    let t_stride = strides[t_idx];
    let data = x.host_copy()?;
    let outer: Vec<usize> = (0..x.rank()).filter(|&a| a != t_idx).collect();
    let outer_sizes: Vec<usize> = outer.iter().map(|&a| x.axes[a].size).collect();
    let outer_total: usize = outer_sizes.iter().product();

    let hann = hann_window(window);
    let mut re = vec![0.0f64; window];
    let mut im = vec![0.0f64; window];

    let mut out = Vec::with_capacity(outer_total * frames * bands);
    let mut coords = vec![0usize; outer.len()];
    for _ in 0..outer_total {
        let mut base = 0usize;
        for (d, &c) in coords.iter().enumerate() {
            base += c * strides[outer[d]];
        }
        for f in 0..frames {
            for n in 0..window {
                re[n] = data[base + (f * hop + n) * t_stride] as f64 * hann[n];
                im[n] = 0.0;
            }
            fft_in_place(&mut re, &mut im);
            for b in 0..bands {
                let mut acc = 0.0f64;
                for k in 0..freq {
                    acc += fb[b * freq + k] * (re[k] * re[k] + im[k] * im[k]);
                }
                out.push(acc as f32);
            }
        }
        for d in (0..outer.len()).rev() {
            coords[d] += 1;
            if coords[d] < outer_sizes[d] {
                break;
            }
            coords[d] = 0;
        }
    }

    let mut axes: Vec<Axis> = x
        .axes
        .iter()
        .map(|a| {
            if a.name == "time" {
                Axis::new("time", frames)
            } else {
                a.clone()
            }
        })
        .collect();
    axes.push(Axis::new("mel", bands));
    produced(
        Op::MelSpectrogram {
            window,
            hop,
            bands,
            rate,
        },
        vec![x.clone()],
        axes,
        out,
    )
}

/// The Hann taper both spectrograms share.
pub(crate) fn hann_window(window: usize) -> Vec<f64> {
    (0..window)
        .map(|n| {
            0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / (window - 1).max(1) as f64).cos()
        })
        .collect()
}

#[cfg(test)]
mod matmul_parity_tests {
    //! The parallel and sequential forms of the matmul core must produce
    //! bit-identical output — that bit-identity is the whole license for
    //! parallelism, so it is tested directly, not assumed from the row
    //! independence argument.

    use super::matmul_rows;

    #[test]
    fn parallel_and_sequential_matmul_are_bit_identical() {
        // Sizes above the parallel cutoff in spirit: enough rows that
        // several workers each take a contiguous block, with a prime-ish
        // shape so chunk boundaries fall awkwardly.
        let (bn, m, k, n) = (3usize, 97usize, 64usize, 48usize);
        let rows = bn * m;
        let a_data: Vec<f32> = (0..rows * k)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 17.0)
            .collect();
        let b_data: Vec<f32> = (0..bn * k * n)
            .map(|i| ((i * 53 % 89) as f32 - 44.0) / 23.0)
            .collect();

        let mut parallel_out = vec![0.0f32; rows * n];
        matmul_rows(
            &a_data,
            &b_data,
            &mut parallel_out,
            bn,
            m,
            k,
            n,
            true,
            false,
        );

        let mut sequential_out = vec![0.0f32; rows * n];
        matmul_rows(
            &a_data,
            &b_data,
            &mut sequential_out,
            bn,
            m,
            k,
            n,
            false,
            false,
        );

        assert_eq!(
            parallel_out, sequential_out,
            "parallel and sequential matmul diverge bitwise"
        );
    }

    #[test]
    fn scalar_indexing_and_vectorized_are_bit_identical() {
        let (bn, m, k, n) = (2usize, 33usize, 20usize, 17usize);
        let rows = bn * m;
        let a_data: Vec<f32> = (0..rows * k)
            .map(|i| ((i * 29 % 67) as f32 - 33.0) / 11.0)
            .collect();
        let b_data: Vec<f32> = (0..bn * k * n)
            .map(|i| ((i * 41 % 71) as f32 - 35.0) / 13.0)
            .collect();

        let mut scalar_out = vec![0.0f32; rows * n];
        matmul_rows(&a_data, &b_data, &mut scalar_out, bn, m, k, n, false, true);

        let mut vectorized_out = vec![0.0f32; rows * n];
        matmul_rows(
            &a_data,
            &b_data,
            &mut vectorized_out,
            bn,
            m,
            k,
            n,
            false,
            false,
        );

        assert_eq!(
            scalar_out, vectorized_out,
            "scalar indexing and vectorized forms diverge bitwise"
        );
    }
}

