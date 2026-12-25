//! The fused Adam step against its own unfused composition — the fusion
//! discipline made testable: per element the same operations in the same
//! order must give the same bits, on every device. If this ever fails, the
//! fusion is wrong, not the test — that is what fusion means.

use galva_tensor::adam::adam_step;
use galva_tensor::{Axis, Tensor, ops};
use std::rc::Rc;

fn shaped(seed: u64) -> (Rc<Tensor>, Rc<Tensor>, Rc<Tensor>) {
    // One parameter with a gradient attached, plus moments — the state adam
    // actually sees, non-trivially distributed so ordering mistakes show.
    let p = Tensor::randn(vec![Axis::new("dim", 8), Axis::new("hidden", 16)], seed).unwrap();
    let m = Tensor::randn(
        vec![Axis::new("dim", 8), Axis::new("hidden", 16)],
        seed + 100,
    )
    .unwrap();
    let v = Tensor::randn(
        vec![Axis::new("dim", 8), Axis::new("hidden", 16)],
        seed + 200,
    )
    .unwrap();
    // v must be positive — moments are — or the square root is noise either way.
    let v = ops::mul(&v, &v).expect("v positive");
    let g = Tensor::randn(
        vec![Axis::new("dim", 8), Axis::new("hidden", 16)],
        seed + 300,
    )
    .unwrap();
    *p.grad.borrow_mut() = Some(Box::new((*g).clone_leaf()));
    (p, m, v)
}

/// The unfused composition, transcribed operation for operation from
/// std/optim.gva's adam() — scalar constants narrowed through the f64 path
/// exactly as the interpreter narrows them.
fn unfused(
    p: &Rc<Tensor>,
    m: &Rc<Tensor>,
    v: &Rc<Tensor>,
    lr: f64,
) -> (Rc<Tensor>, Rc<Tensor>, Rc<Tensor>) {
    let g = {
        let store = p.grad.borrow();
        Rc::new((**store.as_ref().expect("grad")).clone_leaf())
    };
    let beta1 = Tensor::scalar(0.9f64 as f32).unwrap();
    let om1 = Tensor::scalar((1.0f64 - 0.9f64) as f32).unwrap();
    let beta2 = Tensor::scalar(0.999f64 as f32).unwrap();
    let om2 = Tensor::scalar((1.0f64 - 0.999f64) as f32).unwrap();
    let eps = Tensor::scalar(1e-8f64 as f32).unwrap();
    let lr_t = Tensor::scalar(lr as f32).unwrap();

    let mn = ops::add(
        &ops::mul(m, &beta1).expect("mul"),
        &ops::mul(&g, &om1).expect("mul"),
    )
    .expect("add");
    let gg = ops::mul(&g, &g).expect("mul");
    let vn = ops::add(
        &ops::mul(v, &beta2).expect("mul"),
        &ops::mul(&gg, &om2).expect("mul"),
    )
    .expect("add");
    let w1 = ops::mul(&mn, &lr_t).expect("mul");
    let w2 = ops::pow_const(&vn, 0.5).expect("pow");
    let w3 = ops::add(&w2, &eps).expect("add");
    let w4 = ops::div(&w1, &w3).expect("div");
    let pn = ops::sub(p, &w4).expect("sub");
    (pn, mn, vn)
}

fn bits_of(t: &Rc<Tensor>) -> Vec<u32> {
    t.host_copy()
        .expect("host copy")
        .iter()
        .map(|f| f.to_bits())
        .collect()
}

#[test]
fn adam_step_cpu_is_bit_exact_against_the_composition() {
    // The host arithmetic path is the point of this test — pin it in words,
    // or `auto` would place creation on the GPU and the host kernel would
    // never be exercised on a machine that has one.
    galva_tensor::placement::select_cpu();
    let (p, m, v) = shaped(42);
    let (pn_f, mn_f, vn_f) = adam_step(&p, &m, &v, 0.001, 0.9, 0.999, 1e-8).expect("fused");
    let (pn_u, mn_u, vn_u) = unfused(&p, &m, &v, 0.001);
    assert_eq!(
        bits_of(&pn_f),
        bits_of(&pn_u),
        "pNext bits diverge — the fusion reassociated something"
    );
    assert_eq!(bits_of(&mn_f), bits_of(&mn_u), "mNext bits diverge");
    assert_eq!(bits_of(&vn_f), bits_of(&vn_u), "vNext bits diverge");
}

#[test]
fn adam_step_cuda_is_bit_exact_against_the_composition_on_device() {
    if galva_cuda::CudaDevice::open(0).is_err() {
        eprintln!("no CUDA device — skipping, as documented");
        return;
    }
    let dev = galva_cuda::CudaDevice::open(0).expect("device");
    let (pc, mc, vc) = shaped(42);
    let p = galva_tensor::to_cuda(&pc, &dev).expect("up");
    // The gradient must travel with the parameter — clone_leaf keeps residency
    // only when it is set after the move, so set it on the device copy.
    let g_up = {
        let g = pc.grad.borrow();
        galva_tensor::to_cuda(&Rc::new((**g.as_ref().expect("g")).clone_leaf()), &dev)
            .expect("up g")
    };
    *p.grad.borrow_mut() = Some(Box::new((*g_up).clone_leaf()));
    let m = galva_tensor::to_cuda(&mc, &dev).expect("up");
    let v = galva_tensor::to_cuda(&vc, &dev).expect("up");
    let (pn_f, mn_f, vn_f) = adam_step(&p, &m, &v, 0.001, 0.9, 0.999, 1e-8).expect("fused");
    assert!(pn_f.on_cuda(), "fused output must stay on device");
    let (pn_u, mn_u, vn_u) = unfused(&p, &m, &v, 0.001);
    assert_eq!(
        bits_of(&pn_f),
        bits_of(&pn_u),
        "pNext bits diverge on device — the fused kernel is not the composition"
    );
    assert_eq!(
        bits_of(&mn_f),
        bits_of(&mn_u),
        "mNext bits diverge on device"
    );
    assert_eq!(
        bits_of(&vn_f),
        bits_of(&vn_u),
        "vNext bits diverge on device"
    );
}
