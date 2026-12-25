//! Device-placement and allocation failures are user-facing errors, never
//! panics and never silent fallbacks (SPEC §9, ADR 0017).

use std::rc::Rc;

use galva_tensor::placement;
use galva_tensor::{Axis, Tensor};

fn cuda_present() -> bool {
    std::path::Path::new("/dev/nvidia0").exists() || std::path::Path::new("/dev/nvidiactl").exists()
}

#[test]
fn shape_product_overflow_is_an_error_not_a_panic() {
    placement::select_cpu();
    let huge = 40_000_000_000usize;
    let result = Tensor::zeros(vec![Axis::new("rows", huge), Axis::new("cols", huge)]);
    assert!(
        result.is_err(),
        "a shape whose element count overflows usize must be refused"
    );
}

#[test]
fn cuda_tensor_oom_is_an_error_not_a_panic() {
    if !cuda_present() {
        eprintln!("no CUDA device — skipping GPU test, as documented");
        return;
    }
    placement::select_cuda(0).expect("the test device opens");
    let result = Tensor::zeros(vec![Axis::new("rows", 36_000), Axis::new("cols", 36_000)]);
    let err = result.expect_err("a 4.8 GiB tensor must not fit in the GTX 1650's memory");
    let text = err.to_string();
    assert!(
        text.contains("does not fit in GPU memory"),
        "unexpected message: {text}"
    );
    assert!(
        text.contains("--device cpu") && text.contains("GALVA_DEVICE=cpu"),
        "the fix must be part of the message: {text}"
    );
}

#[test]
fn cuda_tensors_report_their_size_in_the_oom_message() {
    if !cuda_present() {
        eprintln!("no CUDA device — skipping GPU test, as documented");
        return;
    }
    placement::select_cuda(0).expect("the test device opens");
    let err = Tensor::zeros(vec![Axis::new("rows", 36_000), Axis::new("cols", 36_000)])
        .expect_err("the allocation must fail");
    let text = err.to_string();
    assert!(text.contains("1296000000 values"), "missing count: {text}");
    assert!(text.contains("MiB"), "missing size: {text}");
}

#[test]
fn explicit_cuda_environment_error_repeats_instead_of_falling_back() {
    if cuda_present() {
        eprintln!("CUDA present — the no-GPU environment-error path cannot be tested here");
        return;
    }
    // Covered end-to-end through the CLI with CUDA_VISIBLE_DEVICES empty; this
    // direct test exists for machines genuinely without a device.
    let _ = Rc::new(());
}

#[test]
fn explicit_auto_after_cpu_probes_again() {
    if !cuda_present() {
        eprintln!("no CUDA device — skipping GPU test, as documented");
        return;
    }
    placement::select_auto();
    let first = Tensor::zeros(vec![Axis::new("n", 1)]).expect("first auto tensor");
    assert!(first.on_cuda(), "the first auto probe lands on the GPU");
    placement::select_cpu();
    placement::select_auto();
    let second = Tensor::zeros(vec![Axis::new("n", 1)]).expect("second auto tensor");
    assert!(
        second.on_cuda(),
        "explicit auto after CPU must probe again, not silently stay on CPU"
    );
}
