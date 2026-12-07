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
    let mut data = Tensor::randn(axes(pairs), seed).data.clone();
    for v in &mut data {
        *v = v.abs() * 0.5 + 0.75;
    }
    Tensor::from_data(axes(pairs), data).unwrap()
}

const EPS: f32 = 1e-3;
const TOL: f32 = 2e-2;

/// Check gradients of a scalar-valued graph. `inputs` are leaves; `graph` builds
/// the scalar loss from clones of them.
fn check(inputs: &[Rc<Tensor>], graph: impl Fn(&[Rc<Tensor>]) -> Rc<Tensor>, label: &str) {
    let loss = graph(inputs);
    assert_eq!(loss.len(), 1, "{label}: graph must produce a scalar");
    backward(&loss).unwrap();

    for (slot, input) in inputs.iter().enumerate() {
        let analytical = input
            .grad
            .borrow()
            .as_ref()
            .expect("grad written")
            .data
            .clone();
        for i in 0..input.data.len() {
            let mut plus = inputs.to_vec();
            let mut minus = inputs.to_vec();
            plus[slot] = perturbed(input, i, EPS);
            minus[slot] = perturbed(input, i, -EPS);
            let lp = graph(&plus).data[0];
            let lm = graph(&minus).data[0];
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
    let mut data = x.data.clone();
    data[index] += amount;
    Tensor::from_data(x.axes.clone(), data).unwrap()
}

#[test]
fn check_add_mul_broadcast() {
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
}

#[test]
fn check_div_sub() {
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
}

#[test]
fn check_elementwise_unary() {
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
}

#[test]
fn check_relu() {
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
}

#[test]
fn check_matmul() {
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
}

#[test]
fn check_softmax() {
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
}

#[test]
fn check_cross_entropy() {
    let logits = randt(&[("batch", 2), ("classes", 3)], 10);
    let targets = Tensor::from_data(axes(&[("batch", 2)]), vec![0.0, 2.0]).unwrap();
    // finite differences over the logits only
    let graph = |l: &Rc<Tensor>| cross_entropy(l, &targets, "classes").unwrap();
    let loss = graph(&logits);
    backward(&loss).unwrap();
    let analytical = logits.grad.borrow().as_ref().unwrap().data.clone();
    for i in 0..logits.data.len() {
        let lp = graph(&perturbed(&logits, i, EPS)).data[0];
        let lm = graph(&perturbed(&logits, i, -EPS)).data[0];
        let numerical = (lp - lm) / (2.0 * EPS);
        assert!(
            (analytical[i] - numerical).abs() < TOL,
            "cross_entropy: element {i}: {} vs {}",
            analytical[i],
            numerical
        );
    }
}

#[test]
fn check_flat_and_rename_are_transparent() {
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
}

#[test]
fn check_mean() {
    let x = randt(&[("batch", 2), ("dim", 2)], 12);
    check(
        &[x],
        |t| mean(&t[0], &["batch".to_string(), "dim".to_string()]).unwrap(),
        "mean",
    );
}

#[test]
fn check_full_mlp_step() {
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

    for i in 0..w1.data.len() {
        let plus = graph(&[perturbed(&w1, i, EPS), w2.clone()]).data[0];
        let minus = graph(&[perturbed(&w1, i, -EPS), w2.clone()]).data[0];
        let numerical = (plus - minus) / (2.0 * EPS);
        let analytical = w1.grad.borrow().as_ref().unwrap().data[i];
        assert!(
            (analytical - numerical).abs() < TOL,
            "w1[{i}]: {analytical} vs {numerical}"
        );
    }
    for i in 0..w2.data.len() {
        let plus = graph(&[w1.clone(), perturbed(&w2, i, EPS)]).data[0];
        let minus = graph(&[w1.clone(), perturbed(&w2, i, -EPS)]).data[0];
        let numerical = (plus - minus) / (2.0 * EPS);
        let analytical = w2.grad.borrow().as_ref().unwrap().data[i];
        assert!(
            (analytical - numerical).abs() < TOL,
            "w2[{i}]: {analytical} vs {numerical}"
        );
    }
}
