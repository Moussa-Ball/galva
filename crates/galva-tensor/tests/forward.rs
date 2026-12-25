//! Forward semantics: shapes, names, and values must all be right.

use galva_tensor::ops::*;
use galva_tensor::{Axis, Tensor};

fn axes(pairs: &[(&str, usize)]) -> Vec<Axis> {
    pairs.iter().map(|(n, s)| Axis::new(*n, *s)).collect()
}

#[test]
fn elementwise_broadcasting_by_name() {
    galva_tensor::placement::select_cpu();
    // a[batch 2, dim 3] + b[dim 3] broadcasts over batch.
    let a = Tensor::from_data(
        axes(&[("batch", 2), ("dim", 3)]),
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    )
    .unwrap();
    let b = Tensor::from_data(axes(&[("dim", 3)]), vec![10.0, 20.0, 30.0]).unwrap();
    let out = add(&a, &b).unwrap();
    assert_eq!(out.axes, axes(&[("batch", 2), ("dim", 3)]));
    assert_eq!(out.cpu(), vec![11.0, 22.0, 33.0, 14.0, 25.0, 36.0]);
}

#[test]
fn outer_product_by_name_union() {
    galva_tensor::placement::select_cpu();
    // a[batch 2] * b[dim 3] — disjoint names produce the outer product.
    let a = Tensor::from_data(axes(&[("batch", 2)]), vec![1.0, 2.0]).unwrap();
    let b = Tensor::from_data(axes(&[("dim", 3)]), vec![1.0, 2.0, 3.0]).unwrap();
    let out = mul(&a, &b).unwrap();
    assert_eq!(out.axes, axes(&[("batch", 2), ("dim", 3)]));
    assert_eq!(out.cpu(), vec![1.0, 2.0, 3.0, 2.0, 4.0, 6.0]);
}

#[test]
fn mismatched_shared_axis_is_an_error_in_plain_words() {
    galva_tensor::placement::select_cpu();
    let a = Tensor::zeros(axes(&[("dim", 3)])).unwrap();
    let b = Tensor::zeros(axes(&[("dim", 4)])).unwrap();
    let err = add(&a, &b).unwrap_err();
    assert!(
        err.0.contains("dim"),
        "error should name the axis: {}",
        err.0
    );
    assert!(err.0.contains("don't fit together"));
}

#[test]
fn matmul_is_contraction() {
    galva_tensor::placement::select_cpu();
    // x[batch 2, dim 3] @ w[dim 3, hidden 2] → [batch 2, hidden 2]
    let x = Tensor::from_data(
        axes(&[("batch", 2), ("dim", 3)]),
        vec![1.0, 0.0, 2.0, 0.0, 1.0, 1.0],
    )
    .unwrap();
    let w = Tensor::from_data(
        axes(&[("dim", 3), ("hidden", 2)]),
        vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0],
    )
    .unwrap();
    let out = contract(&x, &w, &["dim".to_string()]).unwrap();
    assert_eq!(out.axes, axes(&[("batch", 2), ("hidden", 2)]));
    // row 0: [1,0,2] · w = [1+2, 0+2] = [3, 2]; row 1: [0,1,1] · w = [1, 2]
    assert_eq!(out.cpu(), vec![3.0, 2.0, 1.0, 2.0]);
}

#[test]
fn contraction_with_batch_axes() {
    galva_tensor::placement::select_cpu();
    // Batched matmul: a[batch 2, dim 2], b[batch 2, dim 2, hidden 1] — hmm use
    // simpler: vectors per batch contracted pointwise.
    let a = Tensor::from_data(axes(&[("batch", 2), ("dim", 2)]), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    let b = Tensor::from_data(axes(&[("batch", 2), ("dim", 2)]), vec![1.0, 1.0, 1.0, 1.0]).unwrap();
    let out = contract(&a, &b, &["dim".to_string()]).unwrap();
    assert_eq!(out.axes, axes(&[("batch", 2)]));
    assert_eq!(out.cpu(), vec![3.0, 7.0]);
}

#[test]
fn reductions_remove_axes() {
    galva_tensor::placement::select_cpu();
    let x = Tensor::from_data(axes(&[("batch", 2), ("dim", 2)]), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    let s = sum(&x, &["dim".to_string()]).unwrap();
    assert_eq!(s.axes, axes(&[("batch", 2)]));
    assert_eq!(s.cpu(), vec![3.0, 7.0]);
    let m = mean(&x, &["dim".to_string(), "batch".to_string()]).unwrap();
    assert_eq!(m.axes.len(), 0);
    assert_eq!(m.cpu()[0], 2.5);
}

#[test]
fn softmax_rows_sum_to_one() {
    galva_tensor::placement::select_cpu();
    let x = Tensor::from_data(
        axes(&[("batch", 2), ("classes", 3)]),
        vec![1.0, 2.0, 3.0, 1.0, 1.0, 1.0],
    )
    .unwrap();
    let s = softmax(&x, "classes").unwrap();
    for row in 0..2 {
        let total: f32 = (0..3).map(|k| s.cpu()[row * 3 + k]).sum();
        assert!((total - 1.0).abs() < 1e-6, "row {row} sums to {total}");
    }
    // uniform logits → uniform probabilities
    assert!((s.cpu()[3] - 1.0 / 3.0).abs() < 1e-6);
}

#[test]
fn cross_entropy_matches_manual_computation() {
    galva_tensor::placement::select_cpu();
    // one example, two classes, correct class 0 with logits [2, 0].
    let logits = Tensor::from_data(axes(&[("batch", 1), ("classes", 2)]), vec![2.0, 0.0]).unwrap();
    let targets = Tensor::from_data(axes(&[("batch", 1)]), vec![0.0]).unwrap();
    let loss = cross_entropy(&logits, &targets, "classes").unwrap();
    // loss = -2 + log(e² + e⁰) = -2 + ln(8.389) hmm compute: e^2=7.389, +1 = 8.389, ln = 2.1269 → 0.1269
    let expect = -2.0f32 + (7.389056f32 + 1.0).ln();
    assert!(
        (loss.cpu()[0] - expect).abs() < 1e-4,
        "{} vs {}",
        loss.cpu()[0],
        expect
    );
}

#[test]
fn flat_merges_axes_row_major() {
    galva_tensor::placement::select_cpu();
    let x = Tensor::from_data(
        axes(&[("batch", 1), ("rows", 2), ("cols", 2)]),
        vec![1.0, 2.0, 3.0, 4.0],
    )
    .unwrap();
    let f = x
        .flat(&["rows".to_string(), "cols".to_string()], "pixels")
        .unwrap();
    assert_eq!(f.axes, axes(&[("batch", 1), ("pixels", 4)]));
    assert_eq!(f.cpu(), vec![1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn rename_changes_meaning() {
    galva_tensor::placement::select_cpu();
    let x = Tensor::from_data(axes(&[("tokens", 2)]), vec![1.0, 2.0]).unwrap();
    let r = x
        .rename(&[("tokens".to_string(), "keys".to_string())])
        .unwrap();
    assert_eq!(r.axes, axes(&[("keys", 2)]));
    assert_eq!(r.cpu(), x.cpu());
}

#[test]
fn scalar_broadcast() {
    galva_tensor::placement::select_cpu();
    let x = Tensor::from_data(axes(&[("dim", 2)]), vec![2.0, 4.0]).unwrap();
    let out = mul(&x, &Tensor::scalar(0.5).unwrap()).unwrap();
    assert_eq!(out.cpu(), vec![1.0, 2.0]);
}
