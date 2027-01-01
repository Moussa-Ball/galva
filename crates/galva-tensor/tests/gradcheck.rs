// Tests index flat buffers directly; explicit indices read truer.
#![allow(clippy::needless_range_loop)]
//! Finite-difference gradient checks — the AGENTS.md-required proof that
//! backward rules agree with reality. For every op: perturb each input element
//! by ±ε, measure how the scalar output actually moves, compare to backward().

use std::rc::Rc;

use galva_tensor::backward;
use galva_tensor::ops::*;
use galva_tensor::{Axis, Tensor};

fn axes(pairs: &[(&str, usize)]) -> Vec<Axis> {
    pairs.iter().map(|(n, s)| Axis::new(*n, *s)).collect()
}

fn randt(pairs: &[(&str, usize)], seed: u64) -> Rc<Tensor> {
    // tame positive-ish values: stable for finite differences and valid for log
    let mut data = Tensor::randn(axes(pairs), seed)
        .unwrap()
        .host_copy()
        .unwrap();
    for v in &mut data {
        *v = v.abs() * 0.5 + 0.75;
    }
    Tensor::from_data(axes(pairs), data).unwrap()
}

const EPS: f32 = 1e-3;
const TOL: f32 = 2e-2;

/// Run one finite-difference body on the CPU oracle and then, when a device
/// opens, with creation pinned to CUDA. ADR 0017 §7 requires both answers:
/// the same backward rule must agree with finite differences wherever the
/// tape ran. Constructors resolve through placement, so the second pass's
/// leaves — including every perturbed leaf — are genuinely device-resident.
fn on_each_device(body: impl Fn()) {
    galva_tensor::placement::select_cpu();
    body();
    if !galva_cuda::is_available() {
        eprintln!("no CUDA device — gradcheck ran on CPU only, as documented");
        return;
    }
    galva_tensor::placement::select_cuda(0).expect("CUDA opens after is_available");
    body();
}

/// Check gradients of a scalar-valued graph. `inputs` are leaves; `graph` builds
/// the scalar loss from clones of them.
fn check(inputs: &[Rc<Tensor>], graph: impl Fn(&[Rc<Tensor>]) -> Rc<Tensor>, label: &str) {
    let loss = graph(inputs);
    assert_eq!(loss.len(), 1, "{label}: graph must produce a scalar");
    backward(&loss).unwrap();

    let expect_cuda = galva_tensor::placement::cuda_selected();
    assert!(
        inputs.iter().all(|t| t.on_cuda() == expect_cuda),
        "{label}: gradcheck inputs must live on the selected device"
    );
    let inputs_on_cuda = inputs.iter().any(|t| t.on_cuda());
    for (slot, input) in inputs.iter().enumerate() {
        let analytical = input
            .grad
            .borrow()
            .as_ref()
            .expect("grad written")
            .host_copy()
            .expect("grad reads back");
        for i in 0..input.len() {
            let mut plus = inputs.to_vec();
            let mut minus = inputs.to_vec();
            plus[slot] = perturbed(input, i, EPS);
            minus[slot] = perturbed(input, i, -EPS);
            if inputs_on_cuda {
                assert!(
                    plus[slot].on_cuda() && minus[slot].on_cuda(),
                    "{label}: perturbed leaves must live on the GPU in the CUDA pass"
                );
            }
            let lp = graph(&plus).host_copy().expect("loss+ reads back")[0];
            let lm = graph(&minus).host_copy().expect("loss- reads back")[0];
            let numerical = (lp - lm) / (2.0 * EPS);
            let a = analytical[i];
            let diff = (a - numerical).abs();
            assert!(
                diff < TOL || (a - numerical).abs() / numerical.abs().max(1.0) < TOL,
                "{label}: input {slot} element {i}: analytical {a} vs numerical {numerical} (loss+ {lp} loss- {lm})"
            );
        }
    }
}

fn perturbed(x: &Rc<Tensor>, index: usize, amount: f32) -> Rc<Tensor> {
    let mut data = x.host_copy().expect("leaf reads back wherever it lives");
    data[index] += amount;
    let out = Tensor::from_data(x.axes.clone(), data).unwrap();
    assert_eq!(
        x.on_cuda(),
        out.on_cuda(),
        "a perturbed leaf must live on the same device as its input"
    );
    out
}

#[test]
fn check_add_mul_broadcast() {
    on_each_device(|| {
        let a = randt(&[("batch", 2), ("dim", 3)], 1);
        let b = randt(&[("dim", 3)], 2);
        check(
            &[a, b],
            |t| {
                let prod = mul(&t[0], &t[1]).unwrap();
                sum(&prod, &["batch".to_string(), "dim".to_string()]).unwrap()
            },
            "add_mul_broadcast",
        );
    });
}

#[test]
fn check_div_sub() {
    on_each_device(|| {
        let a = randt(&[("dim", 3)], 3);
        let b = randt(&[("dim", 3)], 4);
        check(
            &[a, b],
            |t| {
                let d = div(&t[0], &t[1]).unwrap();
                sum(&d, &["dim".to_string()]).unwrap()
            },
            "div",
        );
    });
}

#[test]
fn check_elementwise_unary() {
    on_each_device(|| {
        let x = randt(&[("dim", 4)], 5);
        check(
            std::slice::from_ref(&x),
            |t| {
                let e = tanh(&t[0]).unwrap();
                sum(&e, &["dim".to_string()]).unwrap()
            },
            "tanh",
        );
        check(
            std::slice::from_ref(&x),
            |t| {
                let e = exp(&t[0]).unwrap();
                sum(&e, &["dim".to_string()]).unwrap()
            },
            "exp",
        );
        check(
            std::slice::from_ref(&x),
            |t| {
                let e = log(&t[0]).unwrap(); // inputs positive by construction
                sum(&e, &["dim".to_string()]).unwrap()
            },
            "log",
        );
        check(
            std::slice::from_ref(&x),
            |t| {
                let e = pow_const(&t[0], 3.0).unwrap();
                sum(&e, &["dim".to_string()]).unwrap()
            },
            "pow3",
        );
        check(
            std::slice::from_ref(&x),
            |t| {
                let e = sigmoid(&t[0]).unwrap();
                sum(&e, &["dim".to_string()]).unwrap()
            },
            "sigmoid",
        );
    });
}

#[test]
fn check_relu() {
    on_each_device(|| {
        // positive-only inputs (finite difference breaks exactly at the kink)
        let x = randt(&[("dim", 4)], 6);
        check(
            &[x],
            |t| {
                let e = relu(&t[0]).unwrap();
                sum(&e, &["dim".to_string()]).unwrap()
            },
            "relu",
        );
    });
}

#[test]
fn check_matmul() {
    on_each_device(|| {
        let x = randt(&[("batch", 2), ("dim", 3)], 7);
        let w = randt(&[("dim", 3), ("hidden", 2)], 8);
        check(
            &[x, w],
            |t| {
                let out = contract(&t[0], &t[1], &["dim".to_string()]).unwrap();
                sum(&out, &["batch".to_string(), "hidden".to_string()]).unwrap()
            },
            "matmul",
        );
    });
}

#[test]
fn check_softmax() {
    on_each_device(|| {
        let x = randt(&[("batch", 2), ("classes", 3)], 9);
        check(
            &[x],
            |t| {
                let s = softmax(&t[0], "classes").unwrap();
                // weight outputs so it's not just sum (which has zero grad)
                let weights = Tensor::from_data(
                    axes(&[("batch", 2), ("classes", 3)]),
                    vec![0.5, -1.0, 2.0, 1.5, 0.25, -0.75],
                )
                .unwrap();
                let prod = mul(&s, &weights).unwrap();
                sum(&prod, &["batch".to_string(), "classes".to_string()]).unwrap()
            },
            "softmax",
        );
    });
}

#[test]
fn check_cross_entropy() {
    on_each_device(|| {
        let logits = randt(&[("batch", 2), ("classes", 3)], 10);
        let targets = Tensor::from_data(axes(&[("batch", 2)]), vec![0.0, 2.0]).unwrap();
        // finite differences over the logits only
        let graph = |l: &Rc<Tensor>| cross_entropy(l, &targets, "classes").unwrap();
        let loss = graph(&logits);
        backward(&loss).unwrap();
        let analytical = logits.grad.borrow().as_ref().unwrap().host_copy().unwrap();
        for i in 0..logits.len() {
            let lp = graph(&perturbed(&logits, i, EPS)).host_copy().unwrap()[0];
            let lm = graph(&perturbed(&logits, i, -EPS)).host_copy().unwrap()[0];
            let numerical = (lp - lm) / (2.0 * EPS);
            assert!(
                (analytical[i] - numerical).abs() < TOL,
                "cross_entropy: element {i}: {} vs {}",
                analytical[i],
                numerical
            );
        }
    });
}

#[test]
fn check_flat_and_rename_are_transparent() {
    on_each_device(|| {
        let x = randt(&[("rows", 2), ("cols", 2)], 11);
        check(
            &[x],
            |t| {
                let f = t[0]
                    .flat(&["rows".to_string(), "cols".to_string()], "pixels")
                    .unwrap();
                let r = f
                    .rename(&[("pixels".to_string(), "p".to_string())])
                    .unwrap();
                sum(&r, &["p".to_string()]).unwrap()
            },
            "flat_rename",
        );
    });
}

#[test]
fn check_mean() {
    on_each_device(|| {
        let x = randt(&[("batch", 2), ("dim", 2)], 12);
        check(
            &[x],
            |t| mean(&t[0], &["batch".to_string(), "dim".to_string()]).unwrap(),
            "mean",
        );
    });
}

#[test]
fn check_full_mlp_step() {
    on_each_device(|| {
        // the real thing: a full training step's gradient flow
        let x = randt(&[("batch", 3), ("pixels", 4)], 13);
        let w1 = randt(&[("pixels", 4), ("hidden", 3)], 14);
        let w2 = randt(&[("hidden", 3), ("classes", 2)], 15);
        let targets = Tensor::from_data(axes(&[("batch", 3)]), vec![0.0, 1.0, 0.0]).unwrap();

        let graph = |params: &[Rc<Tensor>]| {
            let h = contract(&x, &params[0], &["pixels".to_string()]).unwrap();
            let h = relu(&h).unwrap();
            let logits = contract(&h, &params[1], &["hidden".to_string()]).unwrap();
            cross_entropy(&logits, &targets, "classes").unwrap()
        };
        let loss = graph(&[w1.clone(), w2.clone()]);
        backward(&loss).unwrap();

        for i in 0..w1.len() {
            let plus = graph(&[perturbed(&w1, i, EPS), w2.clone()])
                .host_copy()
                .unwrap()[0];
            let minus = graph(&[perturbed(&w1, i, -EPS), w2.clone()])
                .host_copy()
                .unwrap()[0];
            let numerical = (plus - minus) / (2.0 * EPS);
            let analytical = w1.grad.borrow().as_ref().unwrap().host_copy().unwrap()[i];
            assert!(
                (analytical - numerical).abs() < TOL,
                "w1[{i}]: {analytical} vs {numerical}"
            );
        }
        for i in 0..w2.len() {
            let plus = graph(&[w1.clone(), perturbed(&w2, i, EPS)])
                .host_copy()
                .unwrap()[0];
            let minus = graph(&[w1.clone(), perturbed(&w2, i, -EPS)])
                .host_copy()
                .unwrap()[0];
            let numerical = (plus - minus) / (2.0 * EPS);
            let analytical = w2.grad.borrow().as_ref().unwrap().host_copy().unwrap()[i];
            assert!(
                (analytical - numerical).abs() < TOL,
                "w2[{i}]: {analytical} vs {numerical}"
            );
        }
    });
}

#[test]
fn check_gather_backward() {
    on_each_device(|| {
        use galva_tensor::ops::{gather, mul, sum};
        // A small embedding table; indices pick rows with repetition.
        let table_data: Vec<f32> = (0..20).map(|i| (i as f32 * 0.37).sin()).collect();
        let make_table = || {
            Tensor::from_data(
                vec![Axis::new("vocab", 5), Axis::new("dim", 4)],
                table_data.clone(),
            )
            .unwrap()
        };
        let indices = Tensor::from_data(
            vec![Axis::new("batch", 2), Axis::new("tokens", 3)],
            vec![0.0, 2.0, 4.0, 3.0, 2.0, 2.0],
        )
        .unwrap();

        let eps = 1e-3f32;
        for flat in 0..20 {
            let mut plus = table_data.clone();
            plus[flat] += eps;
            let mut minus = table_data.clone();
            minus[flat] -= eps;
            let loss_of = |data: Vec<f32>| {
                let t = Tensor::from_data(vec![Axis::new("vocab", 5), Axis::new("dim", 4)], data)
                    .unwrap();
                let g = gather(&t, &indices, "vocab").unwrap();
                // Weight positions differently so repeated indices are distinguishable.
                let weights = Tensor::from_data(
                    g.axes.clone(),
                    (0..g.len()).map(|i| 0.5 + i as f32 * 0.13).collect(),
                )
                .unwrap();
                let prod = mul(&g, &weights).unwrap();
                sum(&prod, &["batch".into(), "tokens".into(), "dim".into()])
                    .unwrap()
                    .host_copy()
                    .unwrap()[0]
            };
            let numerical = (loss_of(plus) - loss_of(minus)) / (2.0 * eps);

            let table = make_table();
            assert_eq!(
                galva_tensor::placement::cuda_selected(),
                table.on_cuda(),
                "the gather input leaf must live on the selected device"
            );
            let g = gather(&table, &indices, "vocab").unwrap();
            let weights = Tensor::from_data(
                g.axes.clone(),
                (0..g.len()).map(|i| 0.5 + i as f32 * 0.13).collect(),
            )
            .unwrap();
            let prod = mul(&g, &weights).unwrap();
            let loss = sum(&prod, &["batch".into(), "tokens".into(), "dim".into()]).unwrap();
            backward(&loss).unwrap();
            let analytical = table.grad.borrow().as_ref().unwrap().host_copy().unwrap()[flat];
            assert!(
                (analytical - numerical).abs() < 1e-2,
                "gather grad at {flat}: analytical {analytical} vs numerical {numerical}"
            );
        }
    });
}

#[test]
fn check_split_backward() {
    on_each_device(|| {
        use galva_tensor::ops::{mul, split_axis, sum};
        let data: Vec<f32> = (0..24).map(|i| (i as f32 * 0.29).cos()).collect();
        let eps = 1e-3f32;
        for flat in 0..24 {
            let loss_of = |d: Vec<f32>| {
                let x = Tensor::from_data(vec![Axis::new("tokens", 2), Axis::new("dim", 12)], d)
                    .unwrap();
                let s = split_axis(
                    &x,
                    "dim",
                    vec![Axis::new("heads", 3), Axis::new("headDim", 4)],
                )
                .unwrap();
                let w = Tensor::from_data(
                    s.axes.clone(),
                    (0..s.len()).map(|i| 0.3 + i as f32 * 0.07).collect(),
                )
                .unwrap();
                let prod = mul(&s, &w).unwrap();
                sum(&prod, &["tokens".into(), "heads".into(), "headDim".into()])
                    .unwrap()
                    .host_copy()
                    .unwrap()[0]
            };
            let mut plus = data.clone();
            plus[flat] += eps;
            let mut minus = data.clone();
            minus[flat] -= eps;
            let numerical = (loss_of(plus) - loss_of(minus)) / (2.0 * eps);

            let x = Tensor::from_data(
                vec![Axis::new("tokens", 2), Axis::new("dim", 12)],
                data.clone(),
            )
            .unwrap();
            assert_eq!(
                galva_tensor::placement::cuda_selected(),
                x.on_cuda(),
                "the split input leaf must live on the selected device"
            );
            let s = split_axis(
                &x,
                "dim",
                vec![Axis::new("heads", 3), Axis::new("headDim", 4)],
            )
            .unwrap();
            let w = Tensor::from_data(
                s.axes.clone(),
                (0..s.len()).map(|i| 0.3 + i as f32 * 0.07).collect(),
            )
            .unwrap();
            let prod = mul(&s, &w).unwrap();
            let loss = sum(&prod, &["tokens".into(), "heads".into(), "headDim".into()]).unwrap();
            backward(&loss).unwrap();
            let analytical = x.grad.borrow().as_ref().unwrap().host_copy().unwrap()[flat];
            assert!(
                (analytical - numerical).abs() < 1e-2,
                "split grad at {flat}: analytical {analytical} vs numerical {numerical}"
            );
        }
    });
}

#[test]
fn check_attention_composite_backward() {
    on_each_device(|| {
        // The transformer attention path as one composite: projections, split,
        // rename, masked softmax, multi-axis contraction — finite-difference checked
        // on the input projection, the path the tiny GPT depends on.
        use galva_tensor::Tensor as T;

        let dim = 4usize;
        let heads = 2usize;
        let head_dim = 2usize;
        let tokens = 3usize;

        let x_data: Vec<f32> = (0..tokens * dim)
            .map(|i| (i as f32 * 0.31).sin() * 0.5)
            .collect();
        let wq_data: Vec<f32> = (0..dim * dim)
            .map(|i| (i as f32 * 0.17).cos() * 0.3)
            .collect();

        // Build the composite once with plain tensors (batch folded into tokens for simplicity).
        let build = |xq: Vec<f32>| {
            let x = T::from_data(
                vec![Axis::new("tokens", tokens), Axis::new("dimIn", dim)],
                xq,
            )
            .unwrap();
            let wq = T::from_data(
                vec![Axis::new("dimIn", dim), Axis::new("dim", dim)],
                wq_data.clone(),
            )
            .unwrap();
            let q = contract(&x, &wq, &["dimIn".into()]).unwrap();
            let q = split_axis(
                &q,
                "dim",
                vec![Axis::new("heads", heads), Axis::new("headDim", head_dim)],
            )
            .unwrap();
            let k = q.rename(&[("tokens".into(), "keys".into())]).unwrap();
            let scores = contract(&q, &k, &["headDim".into()]).unwrap();
            let masked = add(&scores, &causal_mask(tokens, tokens).unwrap()).unwrap();
            let attn = softmax(&masked, "keys").unwrap();
            let v = q.rename(&[("tokens".into(), "keys".into())]).unwrap();
            let out = contract(&attn, &v, &["keys".into()]).unwrap();
            // Reduce to a scalar with non-uniform weights.
            let w = T::from_data(
                out.axes.clone(),
                (0..out.len()).map(|i| 0.2 + i as f32 * 0.05).collect(),
            )
            .unwrap();
            let prod = mul(&out, &w).unwrap();
            sum(&prod, &["tokens".into(), "heads".into(), "headDim".into()]).unwrap()
        };

        let eps = 1e-3f32;
        for flat in 0..tokens * dim {
            let mut plus = x_data.clone();
            plus[flat] += eps;
            let mut minus = x_data.clone();
            minus[flat] -= eps;
            let numerical = (build(plus).host_copy().unwrap()[0]
                - build(minus).host_copy().unwrap()[0])
                / (2.0 * eps);

            let x = T::from_data(
                vec![Axis::new("tokens", tokens), Axis::new("dimIn", dim)],
                x_data.clone(),
            )
            .unwrap();
            assert_eq!(
                galva_tensor::placement::cuda_selected(),
                x.on_cuda(),
                "the attention input leaf must live on the selected device"
            );
            let loss = {
                let wq = T::from_data(
                    vec![Axis::new("dimIn", dim), Axis::new("dim", dim)],
                    wq_data.clone(),
                )
                .unwrap();
                let q = contract(&x, &wq, &["dimIn".into()]).unwrap();
                let q = split_axis(
                    &q,
                    "dim",
                    vec![Axis::new("heads", heads), Axis::new("headDim", head_dim)],
                )
                .unwrap();
                let k = q.rename(&[("tokens".into(), "keys".into())]).unwrap();
                let scores = contract(&q, &k, &["headDim".into()]).unwrap();
                let masked = add(&scores, &causal_mask(tokens, tokens).unwrap()).unwrap();
                let attn = softmax(&masked, "keys").unwrap();
                let v = q.rename(&[("tokens".into(), "keys".into())]).unwrap();
                let out = contract(&attn, &v, &["keys".into()]).unwrap();
                let w = T::from_data(
                    out.axes.clone(),
                    (0..out.len()).map(|i| 0.2 + i as f32 * 0.05).collect(),
                )
                .unwrap();
                let prod = mul(&out, &w).unwrap();
                sum(&prod, &["tokens".into(), "heads".into(), "headDim".into()]).unwrap()
            };
            backward(&loss).unwrap();
            let analytical = x.grad.borrow().as_ref().unwrap().host_copy().unwrap()[flat];
            assert!(
                (analytical - numerical).abs() < 2e-2,
                "attention composite grad at {flat}: analytical {analytical} vs numerical {numerical}"
            );
        }
    });
}

#[test]
fn check_conv_backward() {
    on_each_device(|| {
        // conv1d and conv2d, stride and padding included — input and kernel both
        // verified against finite differences, per AGENTS.md §6.
        for (xshape, wshape, stride, pad, label) in [
            (
                vec![("batch", 2usize), ("chan", 2), ("width", 5)],
                vec![("out", 3usize), ("chan", 2), ("width", 3)],
                1usize,
                0usize,
                "conv1d valid",
            ),
            (
                vec![("batch", 2usize), ("chan", 2), ("width", 5)],
                vec![("out", 2usize), ("chan", 2), ("width", 3)],
                2usize,
                1usize,
                "conv1d strided padded",
            ),
            (
                vec![("batch", 1usize), ("chan", 2), ("height", 4), ("width", 4)],
                vec![("out", 2usize), ("chan", 2), ("height", 3), ("width", 3)],
                1usize,
                1usize,
                "conv2d same-ish",
            ),
        ] {
            let x = randt(
                &xshape.iter().map(|(n, s)| (*n, *s)).collect::<Vec<_>>(),
                11,
            );
            let w = randt(
                &wshape.iter().map(|(n, s)| (*n, *s)).collect::<Vec<_>>(),
                12,
            );
            let spatial: Vec<String> = wshape
                .iter()
                .filter(|(n, _)| *n != "out" && *n != "chan")
                .map(|(n, _)| n.to_string())
                .collect();
            check(
                &[x.clone(), w.clone()],
                move |inputs| {
                    let pads = vec![(pad, pad); 2];
                    let y = conv(&inputs[0], &inputs[1], "chan", stride, 1, &pads).unwrap();
                    let mut all: Vec<String> = vec!["batch".into(), "out".into(), "chan".into()];
                    all.extend(spatial.iter().cloned());
                    let kept: Vec<String> = y
                        .axes
                        .iter()
                        .map(|a| a.name.clone())
                        .filter(|n| {
                            all.contains(n) || !["batch", "out", "chan"].contains(&n.as_str())
                        })
                        .collect();
                    sum(&y, &kept).unwrap()
                },
                label,
            );
        }
    });
}

#[test]
fn check_sin_cos_backward() {
    on_each_device(|| {
        let x = randt(&[("dim", 4usize)], 21);
        check(
            std::slice::from_ref(&x),
            move |i| sum(&sin(&i[0]).unwrap(), &["dim".into()]).unwrap(),
            "sin",
        );
        let x = randt(&[("dim", 4usize)], 22);
        check(
            std::slice::from_ref(&x),
            move |i| sum(&cos(&i[0]).unwrap(), &["dim".into()]).unwrap(),
            "cos",
        );
    });
}

#[test]
fn check_concat_backward() {
    on_each_device(|| {
        let x = randt(&[("tokens", 2usize), ("dim", 3)], 31);
        let y = randt(&[("tokens", 2usize), ("dim", 2)], 32);
        check(
            &[x.clone(), y.clone()],
            move |i| {
                let c = concat(&i[0], &i[1], "dim").unwrap();
                sum(&c, &["tokens".into(), "dim".into()]).unwrap()
            },
            "concat over dim",
        );
    });
}

#[test]
fn check_dilated_conv_and_upsample_backward() {
    on_each_device(|| {
        // Dilation spreads the taps — verified against finite differences
        // like every differentiable op.
        let x = randt(&[("chan", 2usize), ("time", 8)], 31);
        let w = randt(&[("out", 2usize), ("chan", 2), ("time", 3)], 32);
        check(
            &[x.clone(), w.clone()],
            move |inputs| {
                let y = conv(&inputs[0], &inputs[1], "chan", 1, 2, &[(4, 0)]).unwrap();
                sum(&y, &["out".into(), "time".into()]).unwrap()
            },
            "conv1d dilated causal",
        );

        // Upsample's gradient gathers the copies — same verification.
        let u = randt(&[("time", 4usize), ("chan", 2)], 33);
        check(
            std::slice::from_ref(&u),
            move |inputs| {
                let y = upsample(&inputs[0], "time", 3).unwrap();
                sum(&y, &["time".into(), "chan".into()]).unwrap()
            },
            "upsample x3",
        );
    });
}

#[test]
fn check_mel_spectrogram_backward() {
    // CPU only — the backward is one host kernel today, and finite differences
    // on a small window is the honest verification either way.
    let x = randt(&[("time", 32usize)], 41);
    check(
        std::slice::from_ref(&x),
        move |inputs| {
            let y = mel_spectrogram(&inputs[0], 16, 8, 4, 8000.0).unwrap();
            sum(&y, &["time".into(), "mel".into()]).unwrap()
        },
        "melSpectrogram chain",
    );
}

#[test]
fn check_abs_backward() {
    // Mixed signs are the whole point: away from zero the rule is sign(x);
    // the standard subgradient at exactly zero is 0 — finite differences
    // there measure 0.5·(f(x+ε)−f(x−ε))/ε = 0 for |x| symmetric around 0,
    // which matches the rule exactly.
    on_each_device(|| {
        let x = Tensor::from_data(
            axes(&[("t", 5)]),
            vec![-1.3, 0.0, 0.7, -0.2, 1.9],
        )
        .unwrap();
        check(&[x], |i| sum(&abs(&i[0]).unwrap(), &["t".to_string()]).unwrap(), "abs");
    });
}
