//! Reverse-mode automatic differentiation.
//!
//! `backward(loss)` walks the graph in decreasing id order — construction order is
//! a valid topological order, so no explicit sort is needed — and writes gradients
//! into every reachable leaf tensor's `grad` cell.
//!
//! Every rule is checked against finite differences in the test suite; a gradient
//! that disagrees with reality is worse than no gradient at all.

// Index arithmetic here is inherently strided; explicit indices read truer.
#![allow(clippy::needless_range_loop)]

use std::collections::HashMap;
use std::rc::Rc;

use crate::ops::*;
use crate::{Axis, Op, Result, Storage, Tensor, arrange, err};

/// Compute the gradients of `loss` (a scalar) with respect to every leaf tensor
/// it was built from. Gradients land in each leaf's `grad` cell.
pub fn backward(loss: &Rc<Tensor>) -> Result<()> {
    let _t_total = crate::census::time_op("t_backward_all", 0);
    let _nodeless = crate::enter_backward();
    // Watch counts steps by backward passes: forward+backward of iteration N
    // are both step N because the counter moves when the pass ends.
    crate::watch::backward_begin();
    let outcome = backward_inner(loss);
    crate::watch::backward_end();
    // The step's natural synchronization point: device-side scan results for
    // every operation of the step are answered here, one copy for all —
    // never one per operation (ADR 0018 slice 5). Detection of the forward
    // pass's faults lands here too: still the step they belong to.
    if outcome.is_ok() && crate::watch::enabled() {
        crate::cuda_scan::drain()?;
    }
    outcome
}

fn backward_inner(loss: &Rc<Tensor>) -> Result<()> {
    if loss.len() != 1 {
        return err(format!(
            "backward needs a single number — this tensor has shape {}",
            loss.shape_words()
        ));
    }
    // Collect every tensor in the graph, indexed by id.
    let mut nodes: HashMap<u64, Rc<Tensor>> = HashMap::new();
    let mut stack = vec![loss.clone()];
    while let Some(t) = stack.pop() {
        if nodes.contains_key(&t.id) {
            continue;
        }
        if let Some(node) = &t.node {
            for input in &node.inputs {
                stack.push(input.clone());
            }
        }
        nodes.insert(t.id, t);
    }

    // Adjoints: accumulated gradient per tensor id. Seed with dLoss/dLoss = 1 —
    // on the loss's own device, because the tape runs where the forward ran;
    // a CPU seed into a device graph is the mixing the dispatch refuses.
    let seed = if loss.on_cuda() {
        crate::cuda::ones_seed_cuda(loss)?
    } else {
        Tensor::ones(loss.axes.clone())?
    };
    let mut adjoints: HashMap<u64, Rc<Tensor>> = HashMap::new();
    adjoints.insert(loss.id, seed);

    // Decreasing id order is reverse topological order.
    let mut ordered: Vec<_> = nodes.values().cloned().collect();
    ordered.sort_by_key(|t| std::cmp::Reverse(t.id));

    for tensor in ordered {
        let Some(grad_out) = adjoints.get(&tensor.id).cloned() else {
            continue;
        };
        let Some(node) = &tensor.node else {
            continue; // leaf: nothing to propagate
        };
        let grads = backward_node(&tensor, node, &grad_out)?;
        for (input, grad) in node.inputs.iter().zip(grads) {
            let Some(grad) = grad else { continue };
            match adjoints.get(&input.id) {
                Some(existing) => {
                    adjoints.insert(input.id, add(existing, &grad)?);
                }
                None => {
                    adjoints.insert(input.id, grad);
                }
            }
        }
    }

    // Write gradients into every tensor of the graph. In Galva, `.grad` means
    // the gradient of the loss with respect to this tensor's value — whether it
    // is a leaf parameter or an intermediate (users often scale initialization,
    // as in `w = randn(shape) * 0.5`, and still expect `w.grad` to exist).
    for tensor in nodes.values() {
        if let Some(grad) = adjoints.get(&tensor.id) {
            *tensor.grad.borrow_mut() = Some(Box::new((**grad).clone_leaf()));
        }
    }
    // Statistical sentinels (ADR 0018 slice 7): dead relus and router
    // collapse read their evidence here, once per step, over only the relu
    // and softmax outputs — never fused into production, so the cost is
    // bounded by the few tensors the sentinels are about. Sorted by id:
    // the reports of one step come in program order, deterministically.
    if crate::watch::enabled() {
        statistical_sentinels(&nodes)?;
    }
    // Gradient health (ADR 0018 slice 4): per-step norms of every tensor the
    // interpreter named — the parameters the user recognizes. Norms are
    // accumulated in f64 because squaring large gradients overflows f32 long
    // before the norm itself is remarkable. CUDA gradients are reduced where
    // they live — one kernel per gradient, one copy per step for all of them
    // (slice 5); host copies of megabytes were the measured cost of watch on
    // GPU, and they are gone.
    if crate::watch::enabled() {
        let mut named: Vec<(String, f64, usize)> = Vec::new();
        let mut cuda_grads: Vec<(&galva_cuda::CudaBuffer, usize, String)> = Vec::new();
        for tensor in nodes.values() {
            let Some(name) = crate::watch::lookup_name(tensor.id) else {
                continue;
            };
            let Some(grad) = adjoints.get(&tensor.id) else {
                continue;
            };
            match &grad.storage {
                crate::Storage::Cpu(data) => {
                    let sq: f64 = data.iter().map(|&v| (v as f64) * (v as f64)).sum();
                    named.push((name, sq, data.len()));
                }
                crate::Storage::Cuda(buf) => {
                    cuda_grads.push((buf, grad.len(), name));
                }
            }
        }
        if !cuda_grads.is_empty() {
            let refs: Vec<(&galva_cuda::CudaBuffer, usize)> = cuda_grads
                .iter()
                .map(|(buf, len, _)| (*buf, *len))
                .collect();
            let sqs = crate::cuda_norm::squared_norms(&refs)?;
            for ((_, len, name), sq) in cuda_grads.into_iter().zip(sqs) {
                named.push((name, sq, len));
            }
        }
        crate::watch::check_gradient_norms(&named);
    }
    Ok(())
}

impl Tensor {
    /// A leaf copy of this tensor (no graph node), used for stored gradients.
    /// Public because the optimizer reads its gradient through one: a stored
    /// gradient is a leaf, and composing with it must not resurrect tape.
    pub fn clone_leaf(&self) -> Tensor {
        Tensor {
            id: self.id,
            axes: self.axes.clone(),
            // Gradients live where they were computed — a CUDA adjoint stays
            // on device, sharing the allocation (sound: data is immutable
            // after construction, so sharing can never observe a mutation).
            storage: match &self.storage {
                Storage::Cpu(v) => Storage::Cpu(v.clone()),
                Storage::Cuda(buf) => Storage::Cuda(buf.clone()),
            },
            grad: std::cell::RefCell::new(None),
            node: None,
        }
    }
}

/// Fused elementwise backward kernel: one pass, one allocation, no temporary
/// materialization and no graph-node construction — the composition it
/// replaces computed the same arithmetic per element in the same order, so
/// the result is bit-for-bit identical. `f` receives the input value, the
/// output value and the output gradient of one cell.
fn fused_unary_backward(
    input: &Rc<Tensor>,
    output: &Rc<Tensor>,
    grad_out: &Rc<Tensor>,
    op: &Op,
    f: impl Fn(f32, f32, f32) -> f32,
) -> Result<Rc<Tensor>> {
    if input.on_cuda() {
        return crate::cuda::unary_backward_cuda(input, output, grad_out, op);
    }
    // Elementwise unary ops preserve shape exactly, so cell i means the same
    // coordinates in all three tensors — no index arithmetic at all.
    debug_assert_eq!(input.axes, output.axes);
    debug_assert_eq!(output.axes, grad_out.axes);
    let mut nf = 0usize;
    let mut data = Vec::with_capacity(input.cpu().len());
    // Two loops, one arithmetic — the SPEC's `off` pays nothing, not even a
    // perfectly predicted branch. The fused count makes a non-finite gradient
    // report against the very operation whose backward rule produced it
    // (ADR 0018 slice 4).
    if crate::watch::enabled() {
        for i in 0..input.cpu().len() {
            let r = f(input.cpu()[i], output.cpu()[i], grad_out.cpu()[i]);
            nf += (!r.is_finite()) as usize;
            data.push(r);
        }
    } else {
        for i in 0..input.cpu().len() {
            data.push(f(input.cpu()[i], output.cpu()[i], grad_out.cpu()[i]));
        }
    }
    // Backward never builds tape nodes, so the funnel only scans and wraps.
    crate::produced_fused(
        op.clone(),
        vec![input.clone()],
        input.axes.clone(),
        data,
        nf,
    )
}

/// Gradient of each input of one operation, given the output gradient.
fn backward_node(
    output: &Rc<Tensor>,
    node: &crate::Node,
    grad_out: &Rc<Tensor>,
) -> Result<Vec<Option<Rc<Tensor>>>> {
    let inputs = &node.inputs;
    match &node.op {
        Op::Add => Ok(vec![
            Some(unbroadcast(grad_out, &inputs[0].axes)?),
            Some(unbroadcast(grad_out, &inputs[1].axes)?),
        ]),
        Op::Sub => {
            let neg = neg(grad_out)?;
            Ok(vec![
                Some(unbroadcast(grad_out, &inputs[0].axes)?),
                Some(unbroadcast(&neg, &inputs[1].axes)?),
            ])
        }
        Op::Mul => {
            let ga = mul(grad_out, &inputs[1])?;
            let gb = mul(grad_out, &inputs[0])?;
            Ok(vec![
                Some(unbroadcast(&ga, &inputs[0].axes)?),
                Some(unbroadcast(&gb, &inputs[1].axes)?),
            ])
        }
        Op::Div => {
            // Same shapes end to end — the common case — fuses into a single
            // pass computing both gradients at once. Per element the exact
            // operations of the composition in the exact same order, so
            // bit-for-bit identical: ga = g / b; t1 = b*b; t2 = g*a; gb = -(t2/t1).
            // On device the composition itself dispatches — the fusion is a
            // host optimization, never a correctness requirement.
            if inputs[0].axes == inputs[1].axes
                && inputs[0].axes == grad_out.axes
                && !inputs[0].on_cuda()
            {
                let (a, b) = (&inputs[0], &inputs[1]);
                let mut ga_data = Vec::with_capacity(a.cpu().len());
                let mut gb_data = Vec::with_capacity(a.cpu().len());
                for i in 0..a.cpu().len() {
                    let (av, bv, g) = (a.cpu()[i], b.cpu()[i], grad_out.cpu()[i]);
                    ga_data.push(g / bv);
                    let t1 = bv * bv;
                    let t2 = g * av;
                    gb_data.push(-(t2 / t1));
                }
                return Ok(vec![
                    Some(Tensor::from_data(a.axes.clone(), ga_data)?),
                    Some(Tensor::from_data(b.axes.clone(), gb_data)?),
                ]);
            }
            let ga = div(grad_out, &inputs[1])?;
            // d(a/b)/db = -a / b²
            let b2 = mul(&inputs[1], &inputs[1])?;
            let num = mul(grad_out, &inputs[0])?;
            let gb = neg(&div(&num, &b2)?)?;
            Ok(vec![
                Some(unbroadcast(&ga, &inputs[0].axes)?),
                Some(unbroadcast(&gb, &inputs[1].axes)?),
            ])
        }
        Op::Neg => Ok(vec![Some(fused_unary_backward(
            &inputs[0],
            output,
            grad_out,
            &Op::Neg,
            |_, _, g| -g,
        )?)]),
        Op::PowConst(exponent) => {
            // d x^e = e * x^(e-1) * dx — fused: c = x^(e-1); s = c * e; r = g * s,
            // the composition's exact per-element operation order.
            let e = *exponent;
            Ok(vec![Some(fused_unary_backward(
                &inputs[0],
                output,
                grad_out,
                &Op::PowConst(*exponent),
                move |x, _, g| {
                    let c = x.powf(e - 1.0);
                    let sc = c * e;
                    g * sc
                },
            )?)])
        }
        Op::Exp => Ok(vec![Some(fused_unary_backward(
            &inputs[0],
            output,
            grad_out,
            &Op::Exp,
            |_, y, g| g * y,
        )?)]),
        Op::Log => Ok(vec![Some(fused_unary_backward(
            &inputs[0],
            output,
            grad_out,
            &Op::Log,
            |x, _, g| g / x,
        )?)]),
        Op::Sqrt => {
            // d sqrt(x) = dx / (2 sqrt(x)) — fused: t = y * 2; r = g / t.
            Ok(vec![Some(fused_unary_backward(
                &inputs[0],
                output,
                grad_out,
                &Op::Sqrt,
                |_, y, g| {
                    let t = y * 2.0;
                    g / t
                },
            )?)])
        }
        Op::Abs => {
            // d |x| = sign(x) dx — fused: s = x.signum(); r = g * s.
            Ok(vec![Some(fused_unary_backward(
                &inputs[0],
                output,
                grad_out,
                &Op::Abs,
                // f32::signum(0.0) is 1.0, not the subgradient 0 — branch.
                |x, _, g| g * if x == 0.0 { 0.0 } else { x.signum() },
            )?)])
        }
        Op::Tanh => {
            // d tanh = (1 - tanh²) dx — fused: sq = y * y; om = 1 - sq; r = g * om.
            Ok(vec![Some(fused_unary_backward(
                &inputs[0],
                output,
                grad_out,
                &Op::Tanh,
                |_, y, g| {
                    let sq = y * y;
                    let om = 1.0 - sq;
                    g * om
                },
            )?)])
        }
        Op::Sin => Ok(vec![Some(fused_unary_backward(
            &inputs[0],
            output,
            grad_out,
            &Op::Sin,
            |x, _, g| g * x.cos(),
        )?)]),
        Op::Cos => Ok(vec![Some(fused_unary_backward(
            &inputs[0],
            output,
            grad_out,
            &Op::Cos,
            |x, _, g| -g * x.sin(),
        )?)]),
        Op::PowBase(base) => {
            // d b^x = b^x · ln(b) dx — output-scaled, one multiply by the log.
            let ln = base.ln();
            Ok(vec![Some(fused_unary_backward(
                &inputs[0],
                output,
                grad_out,
                &Op::PowBase(*base),
                move |_, y, g| g * y * ln,
            )?)])
        }
        Op::Relu => {
            // The rule is the same shape as the fused family — on device it
            // rides the ternary kernel with its predicated-select core.
            if inputs[0].on_cuda() {
                return Ok(vec![Some(crate::cuda::unary_backward_cuda(
                    &inputs[0],
                    output,
                    grad_out,
                    &Op::Relu,
                )?)]);
            }
            let mut data = vec![0.0f32; inputs[0].cpu().len()];
            for (i, &v) in inputs[0].cpu().iter().enumerate() {
                data[i] = if v > 0.0 { grad_out.cpu()[i] } else { 0.0 };
            }
            Ok(vec![Some(Tensor::from_data(inputs[0].axes.clone(), data)?)])
        }
        Op::Sigmoid => {
            // fused: om = 1 - y; d = y * om; r = g * d.
            Ok(vec![Some(fused_unary_backward(
                &inputs[0],
                output,
                grad_out,
                &Op::Sigmoid,
                |_, y, g| {
                    let om = 1.0 - y;
                    let d = y * om;
                    g * d
                },
            )?)])
        }
        Op::Sum { over } => Ok(vec![Some(spread(grad_out, &inputs[0].axes, over, 1.0)?)]),
        Op::Mean { over } => {
            let mut count = 1usize;
            for name in over {
                count *= inputs[0].axis(name).map_or(1, |a| a.size);
            }
            Ok(vec![Some(spread(
                grad_out,
                &inputs[0].axes,
                over,
                1.0 / count as f32,
            )?)])
        }
        Op::Contract { over } => backward_contract(output, inputs, over, grad_out),
        Op::Softmax { over } => {
            // dx = y * (dy - sum(dy * y, over)) — the classic softmax jacobian,
            // fused: per fiber, accumulate dot = sum(g*y) in ascending k order
            // (the exact accumulation order of reduce(), so bit-for-bit
            // identical), then write y*(g - dot) — one allocation instead of
            // five intermediate tensors.
            let y = output;
            if y.on_cuda() {
                let pos = y.axis_index(over).unwrap();
                return Ok(vec![Some(crate::cuda::softmax_backward_cuda(
                    y, grad_out, pos,
                )?)]);
            }
            let pos = y.axis_index(over).unwrap();
            let size = y.axes[pos].size;
            let inner: usize = y.axes[pos + 1..].iter().map(|a| a.size).product();
            let outer: usize = y.axes[..pos].iter().map(|a| a.size).product();
            let mut data = vec![0.0f32; y.cpu().len()];
            for o in 0..outer {
                for i in 0..inner {
                    let base = o * size * inner + i;
                    let mut dot = 0.0f32;
                    for k in 0..size {
                        dot += grad_out.cpu()[base + k * inner] * y.cpu()[base + k * inner];
                    }
                    for k in 0..size {
                        let idx = base + k * inner;
                        data[idx] = y.cpu()[idx] * (grad_out.cpu()[idx] - dot);
                    }
                }
            }
            Ok(vec![Some(Tensor::from_data(y.axes.clone(), data)?)])
        }
        Op::CrossEntropy { classes } => backward_cross_entropy(output, inputs, classes, grad_out),
        Op::Flat { .. } | Op::Rename { .. } | Op::Arrange { .. } | Op::Split { .. } => {
            backward_movement(output, node, inputs, grad_out)
        }
        Op::Gather { over } => {
            // Scatter-add: the input row that was picked receives the gradient
            // of every output position that picked it.
            let input = &inputs[0];
            let indices = &inputs[1];
            let pos = input.axis_index(over).unwrap();
            let size = input.axes[pos].size;
            let inner: usize = input.axes[pos + 1..].iter().map(|a| a.size).product();
            let outer: usize = input.axes[..pos].iter().map(|a| a.size).product();
            if input.on_cuda() {
                let idx_host: Vec<f32> = if indices.on_cuda() {
                    indices.host_copy()?
                } else {
                    indices.cpu().to_vec()
                };
                return Ok(vec![
                    Some(crate::cuda::gather_backward_cuda(
                        input, &idx_host, grad_out, pos,
                    )?),
                    None,
                ]);
            }
            let idx_count = indices.len();
            let mut data = vec![0.0f32; input.len()];
            for o in 0..outer {
                for j in 0..idx_count {
                    let idx = indices.cpu()[j] as usize;
                    let dst = (o * size + idx) * inner;
                    let src = (o * idx_count + j) * inner;
                    for i in 0..inner {
                        data[dst + i] += grad_out.cpu()[src + i];
                    }
                }
            }
            let grad_x = Tensor::from_data(input.axes.clone(), data)?;
            // No gradient flows into indices — they are positions, not parameters.
            Ok(vec![Some(grad_x), None])
        }
        Op::Argmax { .. } => Ok(vec![None]),
        // Comparisons are choices — no gradient, like argmax.
        Op::CmpLt | Op::CmpLtEq | Op::CmpGt | Op::CmpGtEq | Op::CmpEq | Op::CmpNotEq => {
            Ok(vec![None, None])
        }
        Op::Narrow { over, start, len } => {
            // The gradient of the input is the output gradient scattered back
            // into its slice, zeros elsewhere.
            let input = &inputs[0];
            let pos = input.axis_index(over).unwrap();
            let size = input.axes[pos].size;
            if input.on_cuda() {
                return Ok(vec![Some(crate::cuda::narrow_backward_cuda(
                    input, grad_out, pos, *start, *len,
                )?)]);
            }
            let inner: usize = input.axes[pos + 1..].iter().map(|a| a.size).product();
            let outer: usize = input.axes[..pos].iter().map(|a| a.size).product();
            let mut data = vec![0.0f32; input.cpu().len()];
            for o in 0..outer {
                let dst = o * size * inner + start * inner;
                let src = o * len * inner;
                data[dst..dst + len * inner]
                    .copy_from_slice(&grad_out.cpu()[src..src + len * inner]);
            }
            let leaf = Tensor::from_data(input.axes.clone(), data)?;
            Ok(vec![Some(leaf)])
        }
        Op::Conv { over, stride, dilation, pads } => {
            // Mirror of the forward motion: grad_x scatters the output gradient
            // back through every window position that read it; grad_w correlates
            // the output gradient with the input. Same axis classification as
            // the forward — verified against finite differences in gradcheck.
            let x = &inputs[0];
            let w = &inputs[1];
            let xc = x.axis_index(over).unwrap();
            let wc = w.axis_index(over).unwrap();
            let mut slide: Vec<(usize, usize)> = Vec::new();
            let mut out_wpos = 0usize;
            for (wi, axis) in w.axes.iter().enumerate() {
                if wi == wc {
                    continue;
                }
                match x.axis_index(&axis.name) {
                    Some(xi) => slide.push((wi, xi)),
                    None => out_wpos = wi,
                }
            }
            let batch_xpos: Vec<usize> = (0..x.axes.len())
                .filter(|xi| *xi != xc && !slide.iter().any(|(_, s)| s == xi))
                .collect();
            let x_strides = crate::strides_of(&x.axes);
            let w_strides = crate::strides_of(&w.axes);
            let go_strides = crate::strides_of(&grad_out.axes);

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
            // grad_out layout: [batch..., out, spatial...] in input batch order.
            let batch_axis_count = batch_xpos.len();
            let out_axis_count = out_sizes.len();
            let n_batch: usize = batch_xpos.iter().map(|xi| x.axes[*xi].size).product();
            let n_out = w.axes[out_wpos].size;
            let n_chan = x.axes[xc].size;
            let n_spatial: usize = out_sizes.iter().product();
            let win_sizes: Vec<usize> = slide.iter().map(|(wi, _)| w.axes[*wi].size).collect();
            let n_win: usize = win_sizes.iter().product();

            // The forward's crossing, mirrored: device-resident operands come
            // down as exact copies, the arithmetic is the host kernel it always
            // was, and the gradients return to the operands' device — residency
            // preserved, the roundtrip counted in the census, never hidden.
            let cross = x.on_cuda() || w.on_cuda() || grad_out.on_cuda();
            let x_host;
            let w_host;
            let go_host;
            let (xd, wd, gd): (&[f32], &[f32], &[f32]) = if cross {
                x_host = x.host_copy()?;
                w_host = w.host_copy()?;
                go_host = grad_out.host_copy()?;
                (&x_host, &w_host, &go_host)
            } else {
                (x.cpu(), w.cpu(), grad_out.cpu())
            };
            let mut gx = vec![0.0f32; xd.len()];
            let mut gw = vec![0.0f32; wd.len()];

            for b in 0..n_batch {
                let mut b_pos = vec![0usize; batch_axis_count];
                let mut rem = b;
                for i in (0..batch_axis_count).rev() {
                    let sz = x.axes[batch_xpos[i]].size;
                    b_pos[i] = rem % sz;
                    rem /= sz;
                }
                let x_batch_offset: usize = batch_xpos
                    .iter()
                    .zip(&b_pos)
                    .map(|(xi, p)| p * x_strides[*xi])
                    .sum();
                // grad_out batch strides live in its own layout — batch axes lead.
                let go_batch_offset: usize = {
                    let mut off = 0usize;
                    let mut rem2 = b;
                    for i in (0..batch_axis_count).rev() {
                        let sz = x.axes[batch_xpos[i]].size;
                        off += (rem2 % sz) * go_strides[i];
                        rem2 /= sz;
                    }
                    off
                };

                for oc in 0..n_out {
                    let w_out_offset = oc * w_strides[out_wpos];
                    let go_out_offset = go_batch_offset + oc * go_strides[batch_axis_count];
                    for sp in 0..n_spatial {
                        let mut spos = vec![0usize; out_axis_count];
                        let mut rem = sp;
                        for i in (0..out_axis_count).rev() {
                            spos[i] = rem % out_sizes[i];
                            rem /= out_sizes[i];
                        }
                        let g = gd[go_out_offset + sp];
                        if g == 0.0 {
                            continue;
                        }
                        for c in 0..n_chan {
                            let x_c = x_batch_offset + c * x_strides[xc];
                            let w_c = w_out_offset + c * w_strides[wc];
                            for k in 0..n_win {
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
                                    gx[x_off] += g * wd[w_off];
                                    gw[w_off] += g * xd[x_off];
                                }
                            }
                        }
                    }
                }
            }

            let grad_x = Tensor::from_data(x.axes.clone(), gx)?;
            let grad_w = Tensor::from_data(w.axes.clone(), gw)?;
            if cross {
                let device = match (&x.storage, &w.storage) {
                    (crate::Storage::Cuda(b), _) => b.device(),
                    (_, crate::Storage::Cuda(b)) => b.device(),
                    _ => {
                        // grad_out alone on device — x and w are host: the
                        // gradients belong with the host operands, nothing
                        // to cross back.
                        return Ok(vec![Some(grad_x), Some(grad_w)]);
                    }
                };
                crate::census::tick("conv_host_crossing", grad_x.len() + grad_w.len());
                let grad_x = crate::to_cuda(&grad_x, &device)?;
                let grad_w = crate::to_cuda(&grad_w, &device)?;
                Ok(vec![Some(grad_x), Some(grad_w)])
            } else {
                Ok(vec![Some(grad_x), Some(grad_w)])
            }
        }
        Op::Upsample { over, factor } => {
            // Replication backward: every input position gathers the output
            // gradients of the `factor` copies it made — the exact transpose.
            let x = &inputs[0];
            let xi = x.axis_index(over).unwrap();
            let in_strides = crate::strides_of(&x.axes);
            let go_strides = crate::strides_of(&grad_out.axes);
            let cross = x.on_cuda() || grad_out.on_cuda();
            let go_host;
            let gd: &[f32] = if cross {
                go_host = grad_out.host_copy()?;
                &go_host
            } else {
                grad_out.cpu()
            };
            let mut gx = vec![0.0f32; x.len()];
            for (in_idx, slot) in gx.iter_mut().enumerate() {
                // Decompose the input position; the output copies live at
                // pos*factor + r along `over` in the output layout.
                let mut rem = in_idx;
                let mut go_off = 0usize;
                let mut over_pos = 0usize;
                for a in (0..x.axes.len()).rev() {
                    let sz = x.axes[a].size;
                    let pos = rem % sz;
                    rem /= sz;
                    if a == xi {
                        over_pos = pos;
                    }
                    let out_pos = if a == xi { pos * factor } else { pos };
                    go_off += out_pos * go_strides[a];
                }
                let mut acc = 0.0f32;
                for r in 0..*factor {
                    acc += gd[go_off + r * go_strides[xi]];
                }
                *slot = acc;
                let _ = in_strides;
                let _ = over_pos;
            }
            let grad_x = Tensor::from_data(x.axes.clone(), gx)?;
            if cross {
                let device = if let crate::Storage::Cuda(b) = &x.storage {
                    b.device()
                } else if let crate::Storage::Cuda(b) = &grad_out.storage {
                    b.device()
                } else {
                    return Ok(vec![Some(grad_x)]);
                };
                crate::census::tick("upsample_host_crossing", grad_x.len());
                Ok(vec![Some(crate::to_cuda(&grad_x, &device)?)])
            } else {
                Ok(vec![Some(grad_x)])
            }
        }
        Op::MelSpectrogram {
            window,
            hop,
            bands,
            rate,
        } => {
            // The analytic chain, verified against finite differences:
            //   dmel[b] → dpower[k] = Σ_b M[b][k]·dmel[b]
            //   dre[k] = 2·re[k]·dpower[k], dim[k] = 2·im[k]·dpower[k]
            //   dx[n]  = w[n]·Σ_k (dre[k]·cos(2πkn/N) − dim[k]·sin(2πkn/N))
            // scatter-added across overlapping frames. The forward FFT is
            // recomputed — deterministic, no storage needed.
            let x = &inputs[0];
            let (window, hop, bands, rate) = (*window, *hop, *bands, *rate);
            let t_idx = x.axis_index("time").unwrap();
            let freq = window / 2;
            let t_size = x.axes[t_idx].size;
            let frames = (t_size - window) / hop + 1;
            let fb = crate::ops::mel_filterbank(window, bands, rate);
            let hann = crate::ops::hann_window(window);
            let strides = x.strides();
            let t_stride = strides[t_idx];

            let x_host;
            let go_host;
            let xd: &[f32] = if x.on_cuda() {
                x_host = x.host_copy()?;
                &x_host
            } else {
                x.cpu()
            };
            let gd: &[f32] = if grad_out.on_cuda() {
                go_host = grad_out.host_copy()?;
                &go_host
            } else {
                grad_out.cpu()
            };

            let outer: Vec<usize> = (0..x.rank()).filter(|&a| a != t_idx).collect();
            let outer_sizes: Vec<usize> = outer.iter().map(|&a| x.axes[a].size).collect();
            let outer_total: usize = outer_sizes.iter().product();

            let mut gx = vec![0.0f64; xd.len()];
            let mut re = vec![0.0f64; window];
            let mut im = vec![0.0f64; window];
            let mut coords = vec![0usize; outer.len()];
            let mut go_idx = 0usize; // contiguous in output layout
            for _ in 0..outer_total {
                let mut base = 0usize;
                for (d, &c) in coords.iter().enumerate() {
                    base += c * strides[outer[d]];
                }
                for f in 0..frames {
                    for n in 0..window {
                        re[n] = xd[base + (f * hop + n) * t_stride] as f64 * hann[n];
                        im[n] = 0.0;
                    }
                    crate::ops::fft_in_place_pub(&mut re, &mut im);
                    // dpower from the filterbank transpose
                    let mut dpower = vec![0.0f64; freq];
                    for b in 0..bands {
                        let g = gd[go_idx] as f64;
                        go_idx += 1;
                        if g == 0.0 {
                            continue;
                        }
                        for k in 0..freq {
                            dpower[k] += fb[b * freq + k] * g;
                        }
                    }
                    // back into the waveform, scatter-added over overlaps
                    for n in 0..window {
                        let mut acc = 0.0f64;
                        for k in 0..freq {
                            let dre = 2.0 * re[k] * dpower[k];
                            let dim = 2.0 * im[k] * dpower[k];
                            let ang = 2.0 * std::f64::consts::PI * k as f64 * n as f64
                                / window as f64;
                            acc += dre * ang.cos() - dim * ang.sin();
                        }
                        gx[base + (f * hop + n) * t_stride] += hann[n] * acc;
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
            let gx: Vec<f32> = gx.iter().map(|v| *v as f32).collect();
            let grad_x = Tensor::from_data(x.axes.clone(), gx)?;
            if x.on_cuda() {
                let crate::Storage::Cuda(b) = &x.storage else {
                    return Ok(vec![Some(grad_x)]);
                };
                crate::census::tick("melSpectrogram_host_crossing", grad_x.len());
                Ok(vec![Some(crate::to_cuda(&grad_x, &b.device())?)])
            } else {
                Ok(vec![Some(grad_x)])
            }
        }
        Op::Concat { over, left } => {
            // The gradient of each side is its slice of the output gradient —
            // narrow already knows how to scatter it back.
            let right = grad_out.axes[grad_out.axis_index(over).unwrap()].size - left;
            let grad_x = crate::ops::narrow(grad_out, over, 0, *left)?;
            let grad_y = crate::ops::narrow(grad_out, over, *left, right)?;
            // The narrowed slices ARE the gradients — same axes, same numbers;
            // relabeling is free of copies wherever the data lives.
            let leaf_x = relabel_preserving_device(&grad_x, inputs[0].axes.clone())?;
            let leaf_y = relabel_preserving_device(&grad_y, inputs[1].axes.clone())?;
            Ok(vec![Some(leaf_x), Some(leaf_y)])
        }
        Op::Scalar => Ok(vec![None]),
    }
}

/// The opposite of broadcasting: sum the gradient over every axis the input did
/// not have, and over axes where the input had size 1.
fn unbroadcast(grad: &Rc<Tensor>, target_axes: &[Axis]) -> Result<Rc<Tensor>> {
    // Sum away axes that do not exist in the target at all.
    let extra: Vec<String> = grad
        .axes
        .iter()
        .filter(|a| !target_axes.iter().any(|t| t.name == a.name))
        .map(|a| a.name.clone())
        .collect();
    let mut g = if extra.is_empty() {
        grad.clone()
    } else {
        sum(grad, &extra)?
    };
    // Sum (keeping the axis, size 1) where the target had size 1 but grad is larger.
    for target in target_axes {
        if target.size == 1
            && let Some(axis) = g.axis(&target.name)
            && axis.size != 1
        {
            g = sum_keepdim(&g, &target.name)?;
        }
    }
    arrange_shapeless(&g, target_axes)
}

/// Sum over one axis but keep it as size 1 — internal helper for unbroadcast.
fn sum_keepdim(x: &Rc<Tensor>, name: &str) -> Result<Rc<Tensor>> {
    let summed = sum(x, &[name.to_string()])?;
    let mut axes = summed.axes.clone();
    let insert_at = x.axis_index(name).unwrap().min(axes.len());
    axes.insert(insert_at, Axis::new(name, 1));
    arrange(&summed, &axes)
}

/// Rearrange to the exact target axis order, inserting missing size-1 axes.
fn arrange_shapeless(x: &Rc<Tensor>, target_axes: &[Axis]) -> Result<Rc<Tensor>> {
    if x.axes == target_axes {
        return Ok(x.clone());
    }
    // Expand missing axes as size 1, then arrange to order.
    let mut expanded = x.axes.clone();
    for target in target_axes {
        if x.axis(&target.name).is_none() {
            expanded.push(Axis::new(&target.name, 1));
        }
    }
    let arranged_input = if expanded == x.axes {
        x.clone()
    } else {
        arrange(x, &expanded)?
    };
    arrange(&arranged_input, target_axes)
}

/// The opposite of a reduction: broadcast the gradient back over reduced axes.
fn spread(
    grad: &Rc<Tensor>,
    target_axes: &[Axis],
    over: &[String],
    scale: f32,
) -> Result<Rc<Tensor>> {
    let mut axes = Vec::new();
    for axis in target_axes {
        if over.contains(&axis.name) {
            axes.push(Axis::new(&axis.name, 1));
        } else {
            axes.push(axis.clone());
        }
    }
    // Expand reduced axes as size 1 in grad, then broadcast-arrange to target sizes.
    let arranged_grad = arrange_shapeless(grad, &axes)?;
    let arranged = arrange(&arranged_grad, target_axes)?;
    if (scale - 1.0).abs() < f32::EPSILON {
        Ok(arranged)
    } else {
        let scale = Tensor::scalar(scale)?;
        mul(&arranged, &scale)
    }
}

/// Gradients of a contraction: grad_a = grad_out ⋅ b over b's pass-through axes,
/// grad_b = a ⋅ grad_out over a's pass-through axes.
fn backward_contract(
    output: &Rc<Tensor>,
    inputs: &[Rc<Tensor>],
    over: &[String],
    grad_out: &Rc<Tensor>,
) -> Result<Vec<Option<Rc<Tensor>>>> {
    let (a, b) = (&inputs[0], &inputs[1]);
    // Axes of b that are not contracted and not batch-shared with a.
    let b_free: Vec<String> = b
        .axes
        .iter()
        .filter(|x| !over.contains(&x.name) && a.axis(&x.name).is_none())
        .map(|x| x.name.clone())
        .collect();
    let a_free: Vec<String> = a
        .axes
        .iter()
        .filter(|x| !over.contains(&x.name) && b.axis(&x.name).is_none())
        .map(|x| x.name.clone())
        .collect();
    let grad_a = if b_free.is_empty() {
        // b contributes no free axes: full contraction with b directly.
        contract_full(grad_out, b, output, a)?
    } else {
        contract(grad_out, b, &b_free)?
    };
    let grad_b = if a_free.is_empty() {
        contract_full(a, grad_out, output, b)?
    } else {
        contract(a, grad_out, &a_free)?
    };
    Ok(vec![
        Some(arrange_shapeless(&grad_a, &a.axes)?),
        Some(arrange_shapeless(&grad_b, &b.axes)?),
    ])
}

/// Helper for the degenerate contraction case: contract over every shared axis.
fn contract_full(
    x: &Rc<Tensor>,
    y: &Rc<Tensor>,
    _output: &Rc<Tensor>,
    like: &Rc<Tensor>,
) -> Result<Rc<Tensor>> {
    let shared: Vec<String> = x
        .axes
        .iter()
        .filter(|ax| y.axis(&ax.name).is_some() && like.axis(&ax.name).is_none())
        .map(|ax| ax.name.clone())
        .collect();
    if shared.is_empty() {
        // Broadcast-multiply elementwise — the reduction of contraction.
        return mul(x, y);
    }
    contract(x, y, &shared)
}

/// Backward of the fused softmax cross-entropy: grad = (softmax - one-hot) / cells.
fn backward_cross_entropy(
    output: &Rc<Tensor>,
    inputs: &[Rc<Tensor>],
    classes: &str,
    grad_out: &Rc<Tensor>,
) -> Result<Vec<Option<Rc<Tensor>>>> {
    let (logits, targets) = (&inputs[0], &inputs[1]);
    let probs = softmax(logits, classes)?;
    let pos = logits.axis_index(classes).unwrap();
    let size = logits.axis(classes).unwrap().size;
    if logits.on_cuda() {
        let inner_d: usize = logits.axes[pos + 1..].iter().map(|a| a.size).product();
        let outer_d: usize = logits.axes[..pos].iter().map(|a| a.size).product();
        let cells_d = outer_d * inner_d.max(1);
        let t_host: Vec<f32> = if targets.on_cuda() {
            targets.host_copy()?
        } else {
            targets.cpu().to_vec()
        };
        let scale = grad_out.host_copy()?[0] / cells_d as f32;
        return Ok(vec![
            Some(crate::cuda::cross_entropy_backward_cuda(
                logits, &t_host, &probs, scale, pos,
            )?),
            None,
        ]);
    }
    let inner: usize = logits.axes[pos + 1..].iter().map(|a| a.size).product();
    let outer: usize = logits.axes[..pos].iter().map(|a| a.size).product();
    let cells = outer * inner;
    let mut data = probs.cpu().to_vec();
    for cell in 0..cells {
        let o = cell / inner;
        let i = cell % inner;
        let target = targets.cpu()[cell] as usize;
        let base = o * size * inner + i;
        data[base + target * inner] -= 1.0;
    }
    // Mean reduction divides by the number of cells; scale by the loss gradient.
    let scale = grad_out.cpu()[0] / cells as f32;
    for v in &mut data {
        *v *= scale;
    }
    let _ = output;
    Ok(vec![
        Some(Tensor::from_data(logits.axes.clone(), data)?),
        None, // no gradient for integer targets
    ])
}

/// Movement operations (flat, rename, arrange): backward moves the gradient back
/// the other way. Movement never changes values, only their arrangement.
/// A metadata-only relabeling that respects residency: on device the buffer
/// is shared outright — the data does not move, exactly as the forward
/// movement ops promise — and on the host it copies as it always has.
fn relabel_preserving_device(x: &Rc<Tensor>, axes: Vec<Axis>) -> Result<Rc<Tensor>> {
    if let Storage::Cuda(buf) = &x.storage {
        return Ok(Tensor::raw_cuda_shared_plain(axes, buf.clone()));
    }
    Tensor::from_data(axes, x.cpu().to_vec())
}

fn backward_movement(
    output: &Rc<Tensor>,
    node: &crate::Node,
    inputs: &[Rc<Tensor>],
    grad_out: &Rc<Tensor>,
) -> Result<Vec<Option<Rc<Tensor>>>> {
    let input = &inputs[0];
    match &node.op {
        Op::Rename { renames } => {
            let inverse: Vec<(String, String)> = renames
                .iter()
                .map(|(a, b)| (b.clone(), a.clone()))
                .collect();
            // Rename is metadata-only: backward relabels the same positions back.
            let mut axes = grad_out.axes.clone();
            for (from, to) in &inverse {
                if let Some(pos) = axes.iter().position(|a| &a.name == from) {
                    axes[pos].name = to.clone();
                }
            }
            let relabeled = relabel_preserving_device(grad_out, axes)?;
            arrange_shapeless(&relabeled, &input.axes).map(|g| vec![Some(g)])
        }
        Op::Arrange { .. } => arrange_shapeless(grad_out, &input.axes).map(|g| vec![Some(g)]),
        Op::Flat { .. } | Op::Split { .. } => {
            // Forward keeps the data exactly where it is — only axis meaning
            // changes — so backward is the same relabeling in reverse.
            let _ = output;
            relabel_preserving_device(grad_out, input.axes.clone()).map(|g| vec![Some(g)])
        }
        _ => unreachable!(),
    }
}

/// The statistics one tensor needs for the sentinels, computed where the
/// tensor lives: exact zero count and sum of squares in one pass. On CPU
/// that is a memory read; on CUDA a small reduction kernel — either way the
/// cost is paid once per step, only for relu and softmax outputs.
fn zeros_and_sumsq(tensor: &Rc<Tensor>) -> Result<(usize, f64)> {
    if tensor.on_cuda() {
        return crate::cuda::zeros_sumsq_cuda(tensor);
    }
    let data = tensor.cpu();
    let mut zeros = 0usize;
    let mut sumsq = 0f64;
    for v in data {
        if *v == 0.0 {
            zeros += 1;
        }
        sumsq += (*v as f64) * (*v as f64);
    }
    Ok((zeros, sumsq))
}

/// Read the step's evidence into the two statistical sentinels. One
/// observation per site per step: the consecutive counters in watch.rs do
/// the rest, and the reports — when they fire — carry the layer and line the
/// observation came from.
fn statistical_sentinels(nodes: &HashMap<u64, Rc<Tensor>>) -> Result<()> {
    let mut ordered: Vec<_> = nodes.values().collect();
    ordered.sort_by_key(|t| t.id);
    for tensor in ordered {
        let Some(node) = &tensor.node else { continue };
        let is_relu = matches!(node.op, Op::Relu);
        let softmax_over = match &node.op {
            Op::Softmax { over } => Some(over.clone()),
            _ => None,
        };
        if !is_relu && softmax_over.is_none() {
            continue;
        }
        let (zeros, sumsq) = zeros_and_sumsq(tensor)?;
        if is_relu {
            if let Some(site) = &node.site {
                crate::watch::observe_dead_relu(
                    site,
                    node.layer.clone(),
                    zeros == tensor.len() && !tensor.is_empty(),
                );
            }
        } else if let Some(over) = softmax_over
            && let (Some(site), Some(axis)) = (&node.site, tensor.axis(&over))
        {
            let len = tensor.len();
            if len > 0 && axis.size > 0 {
                // Rows of a softmax sum to one, so the mean of row
                // sum-of-squares is the tensor's own sum of squares
                // scaled — concentration measured without row structure.
                let mean_row_sumsq = sumsq * axis.size as f64 / len as f64;
                crate::watch::observe_router(site, node.layer.clone(), mean_row_sumsq);
            }
        }
    }
    Ok(())
}
