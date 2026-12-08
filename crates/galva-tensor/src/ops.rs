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

use crate::{Axis, Op, Result, Tensor, arrange, err, produced, strides_of};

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

    // Fast path — same axes in the same order (the common case: residuals,
    // gradient accumulation, weight arithmetic). Element i means the same
    // coordinates on both sides, so no index arithmetic at all.
    if a.axes == b.axes {
        let data: Vec<f32> = a
            .data
            .iter()
            .zip(b.data.iter())
            .map(|(x, y)| f(*x, *y))
            .collect();
        return Ok(produced(op, vec![a.clone(), b.clone()], axes, data));
    }
    // Fast path — a plain scalar on either side.
    if b.len() == 1 {
        let data: Vec<f32> = a.data.iter().map(|x| f(*x, b.data[0])).collect();
        return Ok(produced(op, vec![a.clone(), b.clone()], axes, data));
    }
    if a.len() == 1 {
        let data: Vec<f32> = b.data.iter().map(|y| f(a.data[0], *y)).collect();
        return Ok(produced(op, vec![a.clone(), b.clone()], axes, data));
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
    for flat in 0..len {
        data[flat] = f(a.data[ai], b.data[bi]);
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
    Ok(produced(op, vec![a.clone(), b.clone()], axes, data))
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
    let data = x.data.iter().map(|&v| f(v)).collect();
    Ok(produced(op, vec![x.clone()], x.axes.clone(), data))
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

pub fn tanh(x: &Rc<Tensor>) -> Result<Rc<Tensor>> {
    unary(x, Op::Tanh, f32::tanh)
}

pub fn relu(x: &Rc<Tensor>) -> Result<Rc<Tensor>> {
    unary(x, Op::Relu, |v| v.max(0.0))
}

pub fn sigmoid(x: &Rc<Tensor>) -> Result<Rc<Tensor>> {
    unary(x, Op::Sigmoid, |v| 1.0 / (1.0 + (-v).exp()))
}

pub fn pow_const(x: &Rc<Tensor>, exponent: f32) -> Result<Rc<Tensor>> {
    unary(x, Op::PowConst(exponent), move |v| v.powf(exponent))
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
    for &value in &x.data {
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
    Ok(produced(op, vec![x.clone()], out_axes, data))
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
    for bi in 0..bn {
        for mi in 0..m {
            let a_row = (bi * m + mi) * k;
            let out_row = (bi * m + mi) * n;
            for ki in 0..k {
                let av = a_flat.data[a_row + ki];
                if av == 0.0 {
                    continue;
                }
                let b_row = (bi * k + ki) * n;
                if scalar_loops {
                    for ni in 0..n {
                        canon_data[out_row + ni] += av * b_flat.data[b_row + ni];
                    }
                } else {
                    let out_slice = &mut canon_data[out_row..out_row + n];
                    let b_slice = &b_flat.data[b_row..b_row + n];
                    for (o, &bv) in out_slice.iter_mut().zip(b_slice.iter()) {
                        *o += av * bv;
                    }
                }
            }
        }
    }

    // Rearrange the canonical result into the contracted axis order — one more
    // temporary copy, then the single node the graph is supposed to see.
    let canon_axes: Vec<Axis> = batch_axes
        .iter()
        .chain(a_only.iter())
        .chain(b_only.iter())
        .cloned()
        .collect();
    // When the canonical layout already is the requested output order — the
    // common case, [batch, a-only, b-only] with no reordering — the data moves
    // straight into the output tensor. The detour through arrange used to
    // copy every contraction output a second time: never materialize a no-op.
    if canon_axes == out_axes {
        return Ok(produced(
            Op::Contract {
                over: over.to_vec(),
            },
            vec![a.clone(), b.clone()],
            out_axes.to_vec(),
            canon_data,
        ));
    }
    let canon_tensor = Tensor::raw(canon_axes, canon_data);
    let ordered = arrange(&canon_tensor, out_axes)?;
    Ok(produced(
        Op::Contract {
            over: over.to_vec(),
        },
        vec![a.clone(), b.clone()],
        out_axes.to_vec(),
        ordered.data.clone(),
    ))
}

// ---- softmax ----

pub fn softmax(x: &Rc<Tensor>, over: &str) -> Result<Rc<Tensor>> {
    let _t = crate::census::time_op("t_softmax", 0);
    let Some(axis) = x.axis(over) else {
        return err(format!(
            "cannot softmax over `{over}` — this tensor has no such axis"
        ));
    };
    let pos = x.axis_index(over).unwrap();
    let strides = x.strides();
    let stride = strides[pos];
    let size = axis.size;
    let mut data = vec![0.0f32; x.data.len()];
    // For each fiber along the axis: subtract the max, exponentiate, normalize.
    let outer: usize = x.axes[..pos].iter().map(|a| a.size).product();
    let inner: usize = x.axes[pos + 1..].iter().map(|a| a.size).product();
    for o in 0..outer {
        for i in 0..inner {
            let base = o * size * inner + i;
            let mut max = f32::NEG_INFINITY;
            for k in 0..size {
                max = max.max(x.data[base + k * inner]);
            }
            let mut total = 0.0f32;
            for k in 0..size {
                let e = (x.data[base + k * inner] - max).exp();
                data[base + k * inner] = e;
                total += e;
            }
            for k in 0..size {
                data[base + k * inner] /= total;
            }
        }
        let _ = stride;
    }
    Ok(produced(
        Op::Softmax {
            over: over.to_string(),
        },
        vec![x.clone()],
        x.axes.clone(),
        data,
    ))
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
    let inner: usize = logits.axes[pos + 1..].iter().map(|a| a.size).product();
    let outer: usize = logits.axes[..pos].iter().map(|a| a.size).product();
    let cells = outer * inner;
    for cell in 0..cells {
        let target = targets.data[cell] as usize;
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
            max = max.max(logits.data[base + k * inner]);
        }
        let mut sum_exp = 0.0f32;
        for k in 0..size {
            sum_exp += (logits.data[base + k * inner] - max).exp();
        }
        let target = targets.data[cell] as usize;
        loss += -(logits.data[base + target * inner] - max) + sum_exp.ln();
    }
    let mean = loss / cells as f32;
    Ok(produced(
        Op::CrossEntropy {
            classes: classes.to_string(),
        },
        vec![logits.clone(), targets.clone()],
        Vec::new(),
        vec![mean],
    ))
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
    let inner: usize = x.axes[pos + 1..].iter().map(|a| a.size).product();
    let outer: usize = x.axes[..pos].iter().map(|a| a.size).product();
    let mut data = Vec::with_capacity(outer * len * inner);
    for o in 0..outer {
        let base = o * size * inner + start * inner;
        data.extend_from_slice(&x.data[base..base + len * inner]);
    }
    let mut axes = x.axes.clone();
    axes[pos] = Axis::new(over, len);
    Ok(produced(
        Op::Narrow {
            over: over.to_string(),
            start,
            len,
        },
        vec![x.clone()],
        axes,
        data,
    ))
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
    let idx_count = indices.len();
    for (j, raw) in indices.data.iter().enumerate() {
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
            let idx = indices.data[j] as usize;
            let base = (o * size + idx) * inner;
            data.extend_from_slice(&x.data[base..base + inner]);
        }
    }
    let mut axes: Vec<Axis> = x.axes[..pos].to_vec();
    axes.extend(indices.axes.iter().cloned());
    axes.extend(x.axes[pos + 1..].iter().cloned());
    Ok(produced(
        Op::Gather {
            over: over.to_string(),
        },
        vec![x.clone(), indices.clone()],
        axes,
        data,
    ))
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
    let mut axes: Vec<Axis> = x.axes[..pos].to_vec();
    axes.extend(into.iter().cloned());
    axes.extend(x.axes[pos + 1..].iter().cloned());
    Ok(produced(
        Op::Split {
            axis: axis.to_string(),
            into,
        },
        vec![x.clone()],
        axes,
        x.data.clone(),
    ))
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
            let v = x.data[base + c * inner];
            if v > bestv {
                bestv = v;
                best = c;
            }
        }
        data[cell] = best as f32;
    }
    let axes: Vec<Axis> = x.axes.iter().filter(|a| a.name != over).cloned().collect();
    Ok(produced(
        Op::Argmax {
            over: over.to_string(),
        },
        vec![x.clone()],
        axes,
        data,
    ))
}

/// Positions `0, 1, 2, …` along a fresh axis — index arithmetic in the open,
/// the Galva way to build windows: `iota(batch) * tokens + iota(tokens)`.
pub fn iota(axis: Axis) -> Rc<Tensor> {
    let data: Vec<f32> = (0..axis.size).map(|i| i as f32).collect();
    Tensor::from_data(vec![axis], data).expect("iota data always matches its axis")
}

/// An additive causal mask: zeros on and below the diagonal, a large negative
/// above — added to attention scores so a position can only look back.
/// Axes are `[tokens, keys]`; broadcasting spreads it over batch and heads.
pub fn causal_mask(tokens: usize, keys: usize) -> Rc<Tensor> {
    let mut data = vec![0.0f32; tokens * keys];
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
    .expect("causal mask data always matches its axes")
}

fn scalar_matmul() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("GALVA_SCALAR_MATMUL").is_ok())
}
