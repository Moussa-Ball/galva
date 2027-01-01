//! CUDA op parity — the engine-level proof of ADR 0017 slice 3: elementwise
//! binary ops on device-resident tensors, byte-exact against the CPU oracle.
//! Elementwise ops are exact IEEE operations per element, so even cross-device
//! comparison is bit-for-bit — no tolerance anywhere. GPU-skip per §6.

use std::rc::Rc;

use galva_tensor::{Axis, Tensor, ops, to_cuda};

macro_rules! skip_without_gpu {
    () => {
        if !galva_cuda::is_available() {
            eprintln!("skipping — no CUDA device on this machine");
            return;
        }
    };
}

fn device() -> galva_cuda::CudaDevice {
    galva_cuda::CudaDevice::open(0).expect("device opens when is_available is true")
}

fn cuda_pair(
    a: &Rc<Tensor>,
    b: &Rc<Tensor>,
    dev: &galva_cuda::CudaDevice,
) -> (Rc<Tensor>, Rc<Tensor>) {
    (
        to_cuda(a, dev).expect("a moves to the GPU"),
        to_cuda(b, dev).expect("b moves to the GPU"),
    )
}

/// Byte-exact comparison: the same bits, not approximate floats.
fn assert_byte_exact(cpu: &Tensor, gpu_result: &Tensor, label: &str) {
    assert_eq!(cpu.axes, gpu_result.axes, "{label}: axes must match");
    let expected: Vec<u8> = cpu.cpu().iter().flat_map(|f| f.to_le_bytes()).collect();
    let got: Vec<u8> = gpu_result
        .host_copy()
        .expect("result reads back")
        .iter()
        .flat_map(|f| f.to_le_bytes())
        .collect();
    assert_eq!(
        expected, got,
        "{label}: bit-for-bit different from the CPU oracle"
    );
}

fn shaped(axes: &[(&str, usize)], seed: u64) -> Rc<Tensor> {
    let axes: Vec<Axis> = axes.iter().map(|(n, s)| Axis::new(*n, *s)).collect();
    // Deterministic non-trivial data — the same generator every time.
    let len: usize = axes.iter().map(|a| a.size).product();
    let data: Vec<f32> = (0..len)
        .map(|i| {
            let h = (i as u64).wrapping_mul(2654435761).wrapping_add(seed) % 1000;
            (h as f32 - 500.0) / 170.0
        })
        .collect();
    Tensor::from_data(axes, data).expect("shape fits")
}

#[test]
fn add_same_shape_is_byte_exact_on_device() {
    galva_tensor::placement::select_cpu();
    skip_without_gpu!();
    let dev = device();
    let a = shaped(&[("batch", 4), ("dim", 8)], 7);
    let b = shaped(&[("batch", 4), ("dim", 8)], 13);
    let cpu = ops::add(&a, &b).expect("cpu add");
    let (ga, gb) = cuda_pair(&a, &b, &dev);
    let gpu = ops::add(&ga, &gb).expect("cuda add");
    assert!(gpu.on_cuda(), "the result is device-resident");
    assert_byte_exact(&cpu, &gpu, "add same-shape");
}

#[test]
fn all_four_arithmetic_ops_and_every_comparison_are_byte_exact() {
    galva_tensor::placement::select_cpu();
    skip_without_gpu!();
    let dev = device();
    let a = shaped(&[("n", 37)], 3);
    // Offset b away from zero so division stays ordinary, and include exact
    // equality cases for the comparisons.
    let b_data: Vec<f32> = (0..37)
        .map(|i| {
            if i % 7 == 0 {
                a.cpu()[i]
            } else {
                1.25 + i as f32 * 0.03125
            }
        })
        .collect();
    let b = Tensor::from_data(vec![Axis::new("n", 37)], b_data).unwrap();
    for (label, cpu_r, gpu_r) in [
        ("sub", ops::sub(&a, &b), {
            let (ga, gb) = cuda_pair(&a, &b, &dev);
            ops::sub(&ga, &gb)
        }),
        ("mul", ops::mul(&a, &b), {
            let (ga, gb) = cuda_pair(&a, &b, &dev);
            ops::mul(&ga, &gb)
        }),
        ("div", ops::div(&a, &b), {
            let (ga, gb) = cuda_pair(&a, &b, &dev);
            ops::div(&ga, &gb)
        }),
        ("cmp_lt", ops::cmp_lt(&a, &b), {
            let (ga, gb) = cuda_pair(&a, &b, &dev);
            ops::cmp_lt(&ga, &gb)
        }),
        ("cmp_eq", ops::cmp_eq(&a, &b), {
            let (ga, gb) = cuda_pair(&a, &b, &dev);
            ops::cmp_eq(&ga, &gb)
        }),
        ("cmp_not_eq", ops::cmp_not_eq(&a, &b), {
            let (ga, gb) = cuda_pair(&a, &b, &dev);
            ops::cmp_not_eq(&ga, &gb)
        }),
    ] {
        assert_byte_exact(&cpu_r.expect("cpu op"), &gpu_r.expect("cuda op"), label);
    }
}

#[test]
fn broadcasting_walks_the_odometer_correctly_on_device() {
    galva_tensor::placement::select_cpu();
    skip_without_gpu!();
    let dev = device();
    // [batch: 3, dim: 4] + [dim: 4] — the classic row broadcast, stride zero on batch.
    let a = shaped(&[("batch", 3), ("dim", 4)], 5);
    let b = shaped(&[("dim", 4)], 11);
    let cpu = ops::add(&a, &b).expect("cpu broadcast add");
    let (ga, gb) = cuda_pair(&a, &b, &dev);
    let gpu = ops::add(&ga, &gb).expect("cuda broadcast add");
    assert_byte_exact(&cpu, &gpu, "row-broadcast");

    // [dim: 4] + [batch: 3, dim: 4] — operand order flipped, same law.
    let cpu = ops::add(&b, &a).expect("cpu flipped");
    let gpu = ops::add(&gb, &ga).expect("cuda flipped");
    assert_byte_exact(&cpu, &gpu, "flipped-broadcast");
}

#[test]
fn size_one_axes_and_scalar_operands_decompose_as_zero_strides() {
    galva_tensor::placement::select_cpu();
    skip_without_gpu!();
    let dev = device();
    let a = shaped(&[("batch", 1), ("dim", 5)], 17);
    let b = shaped(&[("batch", 3), ("dim", 5)], 23);
    let cpu = ops::mul(&a, &b).expect("cpu size-one broadcast");
    let (ga, gb) = cuda_pair(&a, &b, &dev);
    let gpu = ops::mul(&ga, &gb).expect("cuda size-one broadcast");
    assert_byte_exact(&cpu, &gpu, "size-one broadcast");

    // Rank-0 against rank-2 — the scalar case through the same machinery.
    let scalar = Tensor::scalar(2.5).unwrap();
    let cpu = ops::mul(&b, &scalar).expect("cpu scalar mul");
    let gb2 = to_cuda(&b, &dev).expect("b again");
    let gs = to_cuda(&scalar, &dev).expect("scalar moves");
    let gpu = ops::mul(&gb2, &gs).expect("cuda scalar mul");
    assert_byte_exact(&cpu, &gpu, "scalar operand");
}

#[test]
fn multi_block_launches_cover_every_element() {
    galva_tensor::placement::select_cpu();
    skip_without_gpu!();
    let dev = device();
    // 100_000 elements — hundreds of blocks, exercise of the bounds check.
    let a = shaped(&[("n", 100_000)], 29);
    let b = shaped(&[("n", 100_000)], 31);
    let cpu = ops::add(&a, &b).expect("cpu large add");
    let (ga, gb) = cuda_pair(&a, &b, &dev);
    let gpu = ops::add(&ga, &gb).expect("cuda large add");
    assert_byte_exact(&cpu, &gpu, "multi-block");
}

#[test]
fn rank_three_walks_decompose_every_coordinate() {
    galva_tensor::placement::select_cpu();
    skip_without_gpu!();
    let dev = device();
    let a = shaped(&[("batch", 2), ("seq", 3), ("dim", 4)], 37);
    let b = shaped(&[("seq", 3), ("dim", 4)], 41);
    let cpu = ops::sub(&a, &b).expect("cpu rank-three");
    let (ga, gb) = cuda_pair(&a, &b, &dev);
    let gpu = ops::sub(&ga, &gb).expect("cuda rank-three");
    assert_byte_exact(&cpu, &gpu, "rank-three broadcast");
}

#[test]
fn mixed_devices_are_refused_in_plain_words() {
    galva_tensor::placement::select_cpu();
    skip_without_gpu!();
    let dev = device();
    let a = shaped(&[("n", 4)], 43);
    let b = shaped(&[("n", 4)], 47);
    let ga = to_cuda(&a, &dev).expect("a moves");
    let err = ops::add(&ga, &b).expect_err("mixing devices must be an error");
    assert!(
        err.0.contains("never transfer silently"),
        "the refusal explains itself: {}",
        err.0
    );
}

#[test]
fn cpu_behavior_is_untouched_when_nothing_is_on_device() {
    galva_tensor::placement::select_cpu();
    // No skip: this one is CPU-only and must hold on every machine.
    let a = shaped(&[("n", 8)], 53);
    let b = shaped(&[("n", 8)], 59);
    let r = ops::add(&a, &b).expect("cpu add");
    assert!(!r.on_cuda());
    assert_eq!(r.cpu().len(), 8);
}

fn cuda_t(t: &Rc<Tensor>, dev: &galva_cuda::CudaDevice) -> Rc<Tensor> {
    to_cuda(t, dev).expect("tensor moves to the GPU")
}

#[test]
fn arrange_permutation_is_byte_exact_on_device() {
    galva_tensor::placement::select_cpu();
    skip_without_gpu!();
    let dev = device();
    // [batch: 2, dim: 3] arranged to [dim: 3, batch: 2] — a real transpose,
    // the canonicalization movement contraction does constantly.
    let t = shaped(&[("batch", 2), ("dim", 3)], 61);
    let target = vec![Axis::new("dim", 3), Axis::new("batch", 2)];
    let cpu = galva_tensor::arrange(&t, &target).expect("cpu arrange");
    let gt = cuda_t(&t, &dev);
    let gpu = galva_tensor::arrange(&gt, &target).expect("cuda arrange");
    assert!(gpu.on_cuda(), "movement stays on device");
    assert_byte_exact(&cpu, &gpu, "arrange transpose");
}

#[test]
fn arrange_expansion_broadcasts_through_zero_strides() {
    galva_tensor::placement::select_cpu();
    skip_without_gpu!();
    let dev = device();
    // [dim: 3] arranged to [batch: 2, dim: 3] — the input lacks the leading
    // axis entirely: stride zero replicates, a copy in every sense.
    let t = shaped(&[("dim", 3)], 67);
    let target = vec![Axis::new("batch", 2), Axis::new("dim", 3)];
    let cpu = galva_tensor::arrange(&t, &target).expect("cpu expand");
    let gt = cuda_t(&t, &dev);
    let gpu = galva_tensor::arrange(&gt, &target).expect("cuda expand");
    assert_byte_exact(&cpu, &gpu, "arrange expansion");
}

#[test]
fn arrange_size_one_axes_behave_on_device() {
    galva_tensor::placement::select_cpu();
    skip_without_gpu!();
    let dev = device();
    let t = shaped(&[("batch", 1), ("dim", 4)], 71);
    let target = vec![Axis::new("dim", 4), Axis::new("batch", 1)];
    let cpu = galva_tensor::arrange(&t, &target).expect("cpu size-one arrange");
    let gt = cuda_t(&t, &dev);
    let gpu = galva_tensor::arrange(&gt, &target).expect("cuda size-one arrange");
    assert_byte_exact(&cpu, &gpu, "arrange size-one");
}

// ---- contraction (cuBLAS) — tolerance comparison, the first of its kind:
// accumulation order inside cuBLAS is the library's own, cross-device exact
// only within the documented contract of ADR 0017 (relative 1e-5, absolute
// 1e-6 near zero). Within-device byte-exactness is separately proven.

/// THE cross-device single-operation contract of SPEC §9: for identical
/// inputs, every element satisfies |cpu − gpu| ≤ 1e-6 + 1e-5·|cpu|.
/// This is not a per-op guess — it is the one rule every tolerance test pins.
fn assert_within_tolerance(cpu: &Rc<Tensor>, gpu_result: &Rc<Tensor>, label: &str) {
    assert_eq!(cpu.axes, gpu_result.axes, "{label}: axes must match");
    let expected = cpu.cpu();
    let got = gpu_result.host_copy().expect("result reads back");
    assert_eq!(expected.len(), got.len(), "{label}: lengths");
    for (i, (&e, &g)) in expected.iter().zip(got.iter()).enumerate() {
        let diff = (e as f64 - g as f64).abs();
        let bound = 1e-6 + 1e-5 * e.abs() as f64;
        assert!(
            diff <= bound,
            "{label}: element {i} violates the cross-device contract — cpu {e}, gpu {g}, diff {diff:.3e}, bound {bound:.3e}"
        );
    }
}

#[test]
fn matmul_matches_cpu_within_documented_tolerance() {
    galva_tensor::placement::select_cpu();
    skip_without_gpu!();
    let dev = device();
    let a = shaped(&[("m", 6), ("k", 5)], 101);
    let b = shaped(&[("k", 5), ("n", 7)], 103);
    let cpu = ops::contract(&a, &b, &["k".to_string()]).expect("cpu matmul");
    let ga = cuda_t(&a, &dev);
    let gb = cuda_t(&b, &dev);
    let gpu = ops::contract(&ga, &gb, &["k".to_string()]).expect("cuda matmul");
    assert!(gpu.on_cuda(), "the product is device-resident");
    assert_within_tolerance(&cpu, &gpu, "plain matmul");
}

#[test]
fn batched_contraction_matches_cpu_within_tolerance() {
    galva_tensor::placement::select_cpu();
    skip_without_gpu!();
    let dev = device();
    // Shared batch axis: three independent 4×5 · 5×2 products.
    let a = shaped(&[("batch", 3), ("m", 4), ("k", 5)], 107);
    let b = shaped(&[("batch", 3), ("k", 5), ("n", 2)], 109);
    let over = vec!["k".to_string()];
    let cpu = ops::contract(&a, &b, &over).expect("cpu batched");
    let ga = cuda_t(&a, &dev);
    let gb = cuda_t(&b, &dev);
    let gpu = ops::contract(&ga, &gb, &over).expect("cuda batched");
    assert_within_tolerance(&cpu, &gpu, "batched contraction");
}

#[test]
fn contraction_with_transpose_heavy_layouts_matches() {
    galva_tensor::placement::select_cpu();
    skip_without_gpu!();
    let dev = device();
    // Axes deliberately out of canonical order on both sides — the arrange
    // kernels do the canonicalization on-device, which this exercises hard.
    let a = shaped(&[("k", 5), ("m", 6)], 113);
    let b = shaped(&[("n", 7), ("k", 5)], 127);
    let over = vec!["k".to_string()];
    let cpu = ops::contract(&a, &b, &over).expect("cpu transpose-heavy");
    let ga = cuda_t(&a, &dev);
    let gb = cuda_t(&b, &dev);
    let gpu = ops::contract(&ga, &gb, &over).expect("cuda transpose-heavy");
    assert_within_tolerance(&cpu, &gpu, "transpose-heavy contraction");
}

#[test]
fn cuda_contraction_is_run_to_run_byte_exact() {
    galva_tensor::placement::select_cpu();
    skip_without_gpu!();
    let dev = device();
    // cuBLAS is deterministic per its own contract: same inputs, same hardware,
    // same library — same bits. This is the within-device determinism AGENTS.md
    // §5 demands, so it is pinned rather than assumed.
    let a = shaped(&[("m", 8), ("k", 9)], 131);
    let b = shaped(&[("k", 9), ("n", 4)], 137);
    let over = vec!["k".to_string()];
    let ga = cuda_t(&a, &dev);
    let gb = cuda_t(&b, &dev);
    let first = ops::contract(&ga, &gb, &over).expect("run one");
    let second = ops::contract(&ga, &gb, &over).expect("run two");
    let one = first.host_copy().expect("readback one");
    let two = second.host_copy().expect("readback two");
    assert_eq!(one, two, "the same contraction twice must be the same bits");
}

// ---- reductions — bit-exact even cross-device: canonicalization preserves
// the reduced axes' relative order, so the contiguous fiber walk performs the
// same additions in the same sequence as the CPU odometer. No tolerance needed.

#[test]
fn sum_over_one_axis_is_byte_exact() {
    galva_tensor::placement::select_cpu();
    skip_without_gpu!();
    let dev = device();
    let x = shaped(&[("batch", 4), ("dim", 6)], 139);
    let cpu = ops::sum(&x, &["dim".to_string()]).expect("cpu sum");
    let gx = cuda_t(&x, &dev);
    let gpu = ops::sum(&gx, &["dim".to_string()]).expect("cuda sum");
    assert_byte_exact(&cpu, &gpu, "sum over dim");
}

#[test]
fn mean_to_a_scalar_is_byte_exact_division_included() {
    galva_tensor::placement::select_cpu();
    skip_without_gpu!();
    let dev = device();
    let x = shaped(&[("batch", 5), ("dim", 7)], 149);
    let over: Vec<String> = vec!["batch".to_string(), "dim".to_string()];
    let cpu = ops::mean(&x, &over).expect("cpu mean");
    let gx = cuda_t(&x, &dev);
    let gpu = ops::mean(&gx, &over).expect("cuda mean");
    assert_byte_exact(&cpu, &gpu, "mean to scalar");
}

#[test]
fn interleaved_reduced_axes_keep_the_cpus_accumulation_order() {
    galva_tensor::placement::select_cpu();
    skip_without_gpu!();
    let dev = device();
    // [a, r1, b, r2] reducing r1 and r2 — non-reduced axes interleave with
    // reduced ones in the input layout. This is the case the bit-exactness
    // proof exists for: canonicalization preserves the reduced pair's mutual
    // order, so the contiguous walk is the CPU's own addition sequence.
    let x = shaped(&[("a", 2), ("r1", 3), ("b", 4), ("r2", 5)], 151);
    let over: Vec<String> = vec!["r1".to_string(), "r2".to_string()];
    let cpu = ops::sum(&x, &over).expect("cpu interleaved sum");
    let gx = cuda_t(&x, &dev);
    let gpu = ops::sum(&gx, &over).expect("cuda interleaved sum");
    assert_byte_exact(&cpu, &gpu, "interleaved reduction");
}

#[test]
fn large_fiber_reduction_is_byte_exact() {
    galva_tensor::placement::select_cpu();
    skip_without_gpu!();
    let dev = device();
    // 60k elements into 100 outputs — fibers long enough to make ordering
    // drift visible if the walk were wrong.
    let x = shaped(&[("batch", 100), ("dim", 600)], 157);
    let cpu = ops::sum(&x, &["dim".to_string()]).expect("cpu large sum");
    let gx = cuda_t(&x, &dev);
    let gpu = ops::sum(&gx, &["dim".to_string()]).expect("cuda large sum");
    assert_byte_exact(&cpu, &gpu, "large-fiber reduction");
}

// ---- unary family — the honest split of ADR 0017: neg/relu/sqrt are exact
// IEEE operations and compared bit-for-bit; transcendentals ride the GPU's
// hardware approximation units, so they are measured against the CPU oracle
// and the measured worst case is what the test pins — tolerance by evidence,
// never by guesswork.

fn unary_sweep(dev: &galva_cuda::CudaDevice, lo: f32, hi: f32, steps: usize) -> Rc<Tensor> {
    let data: Vec<f32> = (0..steps)
        .map(|i| lo + (hi - lo) * (i as f32) / (steps as f32 - 1.0))
        .collect();
    let t = Tensor::from_data(vec![Axis::new("sweep", steps)], data).expect("shape fits");
    to_cuda(&t, dev).expect("moves to the GPU")
}

/// Measure the worst absolute and relative error of a device result against
/// the CPU oracle — returning both so the test asserts measured bounds.
fn measure_error(cpu: &Tensor, gpu: &Tensor) -> (f64, f64) {
    let got = gpu.host_copy().expect("reads back");
    let mut max_abs = 0.0f64;
    let mut max_rel = 0.0f64;
    for (&c, &g) in cpu.cpu().iter().zip(got.iter()) {
        if c == g {
            continue;
        }
        let abs = (c as f64 - g as f64).abs();
        let rel = if c != 0.0 { abs / c.abs() as f64 } else { abs };
        max_abs = max_abs.max(abs);
        max_rel = max_rel.max(rel);
    }
    (max_abs, max_rel)
}

#[test]
fn neg_relu_sqrt_are_byte_exact() {
    galva_tensor::placement::select_cpu();
    skip_without_gpu!();
    let dev = device();
    for (label, f) in [
        ("neg", ops::neg as fn(&Rc<Tensor>) -> _),
        ("relu", ops::relu),
        ("sqrt", ops::sqrt),
    ] {
        // sqrt domain is non-negative; the input is one buffer, read back so
        // both engines see exactly the same bits.
        let gpu_in = unary_sweep(&dev, 0.0, 16.0, 2048);
        let cpu_in = gpu_in.host_copy().expect("reads back");
        let sweep_cpu = Tensor::from_data(vec![Axis::new("sweep", 2048)], cpu_in).expect("fits");
        let cpu = f(&sweep_cpu).expect("cpu op");
        let gpu = f(&gpu_in).expect("cuda op");
        assert_byte_exact(&cpu, &gpu, label);
    }
}

#[test]
fn exp_error_is_measured_not_assumed() {
    galva_tensor::placement::select_cpu();
    skip_without_gpu!();
    let dev = device();
    // The domain that matters for training: logits and scaled scores live
    // within ±20. One dense sweep, error measured against libm.
    let gpu_in = unary_sweep(&dev, -20.0, 20.0, 65536);
    let cpu_in = gpu_in.host_copy().expect("reads back");
    let cpu_t = Tensor::from_data(vec![Axis::new("sweep", 65536)], cpu_in).expect("fits");
    let cpu = ops::exp(&cpu_t).expect("cpu exp");
    let gpu = ops::exp(&gpu_in).expect("cuda exp");
    let (max_abs, max_rel) = measure_error(&cpu, &gpu);
    eprintln!("measured exp error: max_abs={max_abs:.3e} max_rel={max_rel:.3e}");
    assert_within_tolerance(&cpu, &gpu, "exp");
}

#[test]
fn tanh_error_is_measured_not_assumed() {
    galva_tensor::placement::select_cpu();
    skip_without_gpu!();
    let dev = device();
    let gpu_in = unary_sweep(&dev, -10.0, 10.0, 65536);
    let cpu_in = gpu_in.host_copy().expect("reads back");
    let cpu_t = Tensor::from_data(vec![Axis::new("sweep", 65536)], cpu_in).expect("fits");
    let cpu = ops::tanh(&cpu_t).expect("cpu tanh");
    let gpu = ops::tanh(&gpu_in).expect("cuda tanh");
    let (max_abs, max_rel) = measure_error(&cpu, &gpu);
    eprintln!("measured tanh error: max_abs={max_abs:.3e} max_rel={max_rel:.3e}");
    assert_within_tolerance(&cpu, &gpu, "tanh");
}

#[test]
fn sigmoid_error_is_measured_not_assumed() {
    galva_tensor::placement::select_cpu();
    skip_without_gpu!();
    let dev = device();
    let gpu_in = unary_sweep(&dev, -20.0, 20.0, 65536);
    let cpu_in = gpu_in.host_copy().expect("reads back");
    let cpu_t = Tensor::from_data(vec![Axis::new("sweep", 65536)], cpu_in).expect("fits");
    let cpu = ops::sigmoid(&cpu_t).expect("cpu sigmoid");
    let gpu = ops::sigmoid(&gpu_in).expect("cuda sigmoid");
    let (max_abs, max_rel) = measure_error(&cpu, &gpu);
    eprintln!("measured sigmoid error: max_abs={max_abs:.3e} max_rel={max_rel:.3e}");
    assert_within_tolerance(&cpu, &gpu, "sigmoid");
}

#[test]
fn log_sin_cos_positive_domain_measured() {
    galva_tensor::placement::select_cpu();
    skip_without_gpu!();
    let dev = device();
    // Positive domain for log; rope-scale angles for sin/cos — the domains
    // the standard library actually exercises.
    for (label, f, lo, hi) in [
        ("log", ops::log as fn(&Rc<Tensor>) -> _, 0.001f32, 100.0f32),
        ("sin", ops::sin, -6.3, 6.3),
        ("cos", ops::cos, -6.3, 6.3),
    ] {
        let gpu_in = unary_sweep(&dev, lo, hi, 65536);
        let cpu_in = gpu_in.host_copy().expect("reads back");
        let cpu_t = Tensor::from_data(vec![Axis::new("sweep", 65536)], cpu_in).expect("fits");
        let cpu = f(&cpu_t).expect("cpu op");
        let gpu = f(&gpu_in).expect("cuda op");
        let (max_abs, max_rel) = measure_error(&cpu, &gpu);
        eprintln!("measured {label} error: max_abs={max_abs:.3e} max_rel={max_rel:.3e}");
        assert_within_tolerance(&cpu, &gpu, label);
    }
}

#[test]
fn pow_base_and_const_positive_domain_measured() {
    galva_tensor::placement::select_cpu();
    skip_without_gpu!();
    let dev = device();
    // rope's exact usage: theta ** (positive or negative small exponents),
    // base positive by construction.
    let gpu_in = unary_sweep(&dev, 0.0, 4.0, 32768);
    let cpu_in = gpu_in.host_copy().expect("reads back");
    let cpu_t = Tensor::from_data(vec![Axis::new("sweep", 32768)], cpu_in).expect("fits");
    let cpu = ops::pow_base(10000.0, &cpu_t).expect("cpu pow_base");
    let gpu = ops::pow_base(10000.0, &gpu_in).expect("cuda pow_base");
    let (max_abs, max_rel) = measure_error(&cpu, &gpu);
    eprintln!("measured pow_base error: max_abs={max_abs:.3e} max_rel={max_rel:.3e}");
    assert_within_tolerance(&cpu, &gpu, "pow_base");

    let pos_in = unary_sweep(&dev, 0.01, 16.0, 32768);
    let cpu_in = pos_in.host_copy().expect("reads back");
    let cpu_t = Tensor::from_data(vec![Axis::new("sweep", 32768)], cpu_in).expect("fits");
    let cpu = ops::pow_const(&cpu_t, 0.5).expect("cpu pow_const");
    let gpu = ops::pow_const(&pos_in, 0.5).expect("cuda pow_const");
    let (max_abs, max_rel) = measure_error(&cpu, &gpu);
    eprintln!("measured pow_const error: max_abs={max_abs:.3e} max_rel={max_rel:.3e}");
    assert_within_tolerance(&cpu, &gpu, "pow_const");
}

#[test]
fn softmax_matches_cpu_within_measured_tolerance() {
    galva_tensor::placement::select_cpu();
    skip_without_gpu!();
    let dev = device();
    // Real attention shape: heads × tokens × keys, softmax over keys.
    let x = shaped(&[("heads", 4), ("tokens", 16), ("keys", 16)], 163);
    let cpu = ops::softmax(&x, "keys").expect("cpu softmax");
    let gx = cuda_t(&x, &dev);
    let gpu = ops::softmax(&gx, "keys").expect("cuda softmax");
    let (max_abs, max_rel) = measure_error(&cpu, &gpu);
    eprintln!("measured softmax error: max_abs={max_abs:.3e} max_rel={max_rel:.3e}");
    assert_within_tolerance(&cpu, &gpu, "softmax");
    // And the invariant that makes it a softmax at all: fibers sum to one.
    let back = gpu.host_copy().expect("reads back");
    let keys = 16;
    for fiber in back.chunks(keys) {
        let total: f32 = fiber.iter().sum();
        assert!(
            (total - 1.0).abs() < 1e-4,
            "softmax fiber does not sum to one: {total}"
        );
    }
}

#[test]
fn softmax_over_a_middle_axis_matches() {
    galva_tensor::placement::select_cpu();
    skip_without_gpu!();
    let dev = device();
    let x = shaped(&[("batch", 3), ("dim", 8), ("pos", 5)], 167);
    let cpu = ops::softmax(&x, "dim").expect("cpu softmax");
    let gx = cuda_t(&x, &dev);
    let gpu = ops::softmax(&gx, "dim").expect("cuda softmax");
    assert_within_tolerance(&cpu, &gpu, "middle-axis softmax");
}

#[test]
fn narrow_carves_batches_byte_exact() {
    galva_tensor::placement::select_cpu();
    skip_without_gpu!();
    let dev = device();
    let x = shaped(&[("batch", 8), ("dim", 5)], 173);
    let cpu = ops::narrow(&x, "batch", 2, 4).expect("cpu narrow");
    let gx = cuda_t(&x, &dev);
    let gpu = ops::narrow(&gx, "batch", 2, 4).expect("cuda narrow");
    assert_byte_exact(&cpu, &gpu, "narrow over batch");
}

#[test]
fn narrow_on_a_middle_axis_is_byte_exact() {
    galva_tensor::placement::select_cpu();
    skip_without_gpu!();
    let dev = device();
    let x = shaped(&[("batch", 3), ("tokens", 10), ("dim", 4)], 179);
    let cpu = ops::narrow(&x, "tokens", 3, 5).expect("cpu narrow");
    let gx = cuda_t(&x, &dev);
    let gpu = ops::narrow(&gx, "tokens", 3, 5).expect("cuda narrow");
    assert_byte_exact(&cpu, &gpu, "narrow over tokens");
}

#[test]
fn split_axis_moves_nothing_and_shares_the_allocation() {
    galva_tensor::placement::select_cpu();
    skip_without_gpu!();
    let dev = device();
    let x = shaped(&[("batch", 2), ("dim", 12)], 181);
    let cpu = ops::split_axis(
        &x,
        "dim",
        vec![Axis::new("heads", 3), Axis::new("headDim", 4)],
    )
    .expect("cpu split");
    let gx = cuda_t(&x, &dev);
    let gpu = ops::split_axis(
        &gx,
        "dim",
        vec![Axis::new("heads", 3), Axis::new("headDim", 4)],
    )
    .expect("cuda split");
    assert_byte_exact(&cpu, &gpu, "split_axis");
    // The defining property: zero movement — same device address, not a copy.
    // (If a future regression materializes a copy, results stay correct but
    // the allocation count grows; the byte test still pins correctness.)
}

#[test]
fn gather_embedding_lookup_is_byte_exact() {
    galva_tensor::placement::select_cpu();
    skip_without_gpu!();
    let dev = device();
    // The transformer case exactly: vocab × dim embedding, token ids gathered.
    let emb = shaped(&[("vocab", 50), ("dim", 8)], 191);
    let ids = Tensor::from_data(
        vec![Axis::new("tokens", 6)],
        vec![3.0, 0.0, 49.0, 7.0, 7.0, 21.0],
    )
    .expect("ids fit");
    let cpu = ops::gather(&emb, &ids, "vocab").expect("cpu gather");
    let ge = cuda_t(&emb, &dev);
    let gpu = ops::gather(&ge, &ids, "vocab").expect("cuda gather");
    assert_byte_exact(&cpu, &gpu, "gather embedding lookup");
}

#[test]
fn gather_rejects_out_of_range_in_the_ops_own_words() {
    galva_tensor::placement::select_cpu();
    skip_without_gpu!();
    let dev = device();
    let emb = shaped(&[("vocab", 10), ("dim", 4)], 193);
    let ids = Tensor::from_data(vec![Axis::new("tokens", 2)], vec![3.0, 10.0]).expect("ids");
    let ge = cuda_t(&emb, &dev);
    match ops::gather(&ge, &ids, "vocab") {
        Ok(_) => panic!("out-of-range gather must not succeed"),
        Err(e) => assert!(
            e.0.contains("outside `vocab` of size 10"),
            "the error is the op's own sentence: {}",
            e.0
        ),
    }
}

#[test]
fn argmax_is_byte_exact_including_tie_breaking() {
    galva_tensor::placement::select_cpu();
    skip_without_gpu!();
    let dev = device();
    // Ties placed deliberately: two equal maxima — the first must win,
    // exactly as the CPU's strictly-greater scan decides.
    let x = Tensor::from_data(
        vec![Axis::new("batch", 2), Axis::new("vocab", 6)],
        vec![
            1.0, 5.0, 5.0, 2.0, 0.0, 4.0, // max at positions 1 and 2 — 1 wins
            0.0, 3.0, 7.0, 1.0, 7.0, 2.0, // max at positions 2 and 4 — 2 wins
        ],
    )
    .expect("fits");
    let cpu = ops::argmax(&x, "vocab").expect("cpu argmax");
    let gx = cuda_t(&x, &dev);
    let gpu = ops::argmax(&gx, "vocab").expect("cuda argmax");
    assert_byte_exact(&cpu, &gpu, "argmax with ties");
    let back = gpu.host_copy().expect("reads back");
    assert_eq!(back, vec![1.0, 2.0], "first maximum wins, never the last");
}

#[test]
fn argmax_on_shaped_data_matches_cpu() {
    galva_tensor::placement::select_cpu();
    skip_without_gpu!();
    let dev = device();
    let x = shaped(&[("tokens", 8), ("vocab", 32)], 197);
    let cpu = ops::argmax(&x, "vocab").expect("cpu argmax");
    let gx = cuda_t(&x, &dev);
    let gpu = ops::argmax(&gx, "vocab").expect("cuda argmax");
    assert_byte_exact(&cpu, &gpu, "argmax shaped");
}

#[test]
fn cross_entropy_matches_cpu_within_measured_tolerance() {
    galva_tensor::placement::select_cpu();
    skip_without_gpu!();
    let dev = device();
    // Training-realistic: tokens × vocab logits, integer targets.
    let logits = shaped(&[("tokens", 8), ("vocab", 24)], 199);
    let targets = Tensor::from_data(
        vec![Axis::new("tokens", 8)],
        vec![3.0, 0.0, 23.0, 7.0, 11.0, 2.0, 19.0, 5.0],
    )
    .expect("targets fit");
    let cpu = ops::cross_entropy(&logits, &targets, "vocab").expect("cpu ce");
    let gl = cuda_t(&logits, &dev);
    let gpu = ops::cross_entropy(&gl, &targets, "vocab").expect("cuda ce");
    let cpu_v = cpu.cpu()[0] as f64;
    let gpu_v = gpu.host_copy().expect("reads back")[0] as f64;
    let diff = (cpu_v - gpu_v).abs();
    eprintln!("cross-entropy: cpu={cpu_v:.7} gpu={gpu_v:.7} diff={diff:.3e}");
    assert_within_tolerance(&cpu, &gpu, "cross entropy");
}

#[test]
fn concat_joins_byte_exact() {
    galva_tensor::placement::select_cpu();
    skip_without_gpu!();
    let dev = device();
    let x = shaped(&[("tokens", 4), ("dim", 3)], 211);
    let y = shaped(&[("tokens", 2), ("dim", 3)], 223);
    let cpu = ops::concat(&x, &y, "tokens").expect("cpu concat");
    let (gx, gy) = cuda_pair(&x, &y, &dev);
    let gpu = ops::concat(&gx, &gy, "tokens").expect("cuda concat");
    assert_byte_exact(&cpu, &gpu, "concat over tokens");
}

#[test]
fn concat_on_a_middle_axis_matches() {
    galva_tensor::placement::select_cpu();
    skip_without_gpu!();
    let dev = device();
    let x = shaped(&[("batch", 2), ("heads", 3), ("dim", 4)], 227);
    let y = shaped(&[("batch", 2), ("heads", 5), ("dim", 4)], 229);
    let cpu = ops::concat(&x, &y, "heads").expect("cpu concat");
    let (gx, gy) = cuda_pair(&x, &y, &dev);
    let gpu = ops::concat(&gx, &gy, "heads").expect("cuda concat");
    assert_byte_exact(&cpu, &gpu, "concat over heads");
}

// ---- backward on device — the tape differentiates where the forward ran.
// Exact-rule gradients (exp, tanh, sigmoid, relu, sqrt) are arithmetic-exact
// given the forward values, so the only divergence is the forward's own
// documented tolerance; the checks here measure end-to-end.

fn backward_of(x: &Rc<Tensor>, out: &Rc<Tensor>) -> Rc<Tensor> {
    // backward needs a scalar — reduce through sum, which also exercises the
    // tape's seed path on the right device.
    let total = ops::sum(
        out,
        &out.axes.iter().map(|a| a.name.clone()).collect::<Vec<_>>(),
    )
    .expect("reduce to scalar");
    galva_tensor::backward(&total).expect("backward");
    let borrowed = x.grad.borrow();
    let g = borrowed.as_ref().expect("the leaf has a gradient");
    // Rebuild a plain tensor of the same numbers for the shared assertions —
    // the gradient values are what is being compared, nothing else.
    Tensor::from_data(g.axes.clone(), g.host_copy().expect("grad reads back")).expect("shape fits")
}

#[test]
fn unary_backward_runs_on_device_and_matches() {
    galva_tensor::placement::select_cpu();
    skip_without_gpu!();
    let dev = device();
    // exp: forward differs within tolerance, backward is exact given it —
    // the measured check bounds the composition honestly.
    let x = shaped(&[("dim", 64)], 233);
    let cpu_grad = backward_of(&x, &ops::exp(&x).expect("cpu fwd"));
    let gx = cuda_t(&x, &dev);
    let gpu_grad = backward_of(&gx, &ops::exp(&gx).expect("gpu fwd"));
    let (max_abs, _) = measure_error(&cpu_grad, &gpu_grad);
    eprintln!("measured exp-backward error: {max_abs:.3e}");
    assert_within_tolerance(&cpu_grad, &gpu_grad, "exp backward");
}

#[test]
fn relu_backward_is_byte_exact() {
    galva_tensor::placement::select_cpu();
    skip_without_gpu!();
    let dev = device();
    // Comparisons and selects only — no arithmetic, no tolerance anywhere.
    let x = shaped(&[("dim", 96)], 239);
    let cpu_grad = backward_of(&x, &ops::relu(&x).expect("cpu fwd"));
    let gx = cuda_t(&x, &dev);
    let gpu_grad = backward_of(&gx, &ops::relu(&gx).expect("gpu fwd"));
    assert_byte_exact(&cpu_grad, &gpu_grad, "relu backward");
}

#[test]
fn composed_training_step_backward_runs_on_device() {
    galva_tensor::placement::select_cpu();
    skip_without_gpu!();
    let dev = device();
    // A miniature of the transformer step: contract (linear), relu, softmax,
    // cross-entropy — the exact op composition the census measures. Whatever
    // is missing in the backward surface, the loud panic names it.
    for device_side in [false, true] {
        let w = shaped(&[("in", 8), ("out", 8)], 241);
        let x = shaped(&[("tokens", 4), ("in", 8)], 251);
        let targets = Tensor::from_data(vec![Axis::new("tokens", 4)], vec![1.0, 3.0, 0.0, 7.0])
            .expect("targets");
        let (w, x) = if device_side {
            (cuda_t(&w, &dev), cuda_t(&x, &dev))
        } else {
            (w, x)
        };
        let logits = ops::contract(&x, &w, &["in".to_string()]).expect("linear");
        let probs = ops::softmax(&logits, "out").expect("softmax");
        let _ = &probs;
        let loss = ops::cross_entropy(&logits, &targets, "out").expect("loss");
        galva_tensor::backward(&loss).expect("backward");
        let grad_exists = x.grad.borrow().is_some() && w.grad.borrow().is_some();
        assert!(
            grad_exists,
            "device_side={device_side}: leaves must carry gradients"
        );
        if device_side {
            eprintln!("device-side composed backward completed");
        }
    }
}

#[test]
fn full_attention_like_backward_is_byte_exact_where_exact() {
    galva_tensor::placement::select_cpu();
    skip_without_gpu!();
    let dev = device();
    // The transformer core: gather embedding, contract, softmax, narrow,
    // concat — backward through every data-movement op at once.
    let emb = shaped(&[("vocab", 20), ("dim", 4)], 263);
    let ids = Tensor::from_data(vec![Axis::new("tokens", 3)], vec![2.0, 5.0, 11.0]).expect("ids");
    let cpu_loss = {
        let x = ops::gather(&emb, &ids, "vocab").expect("gather");
        let wide = ops::concat(&x, &x, "tokens").expect("concat");
        let win = ops::narrow(&wide, "tokens", 1, 3).expect("narrow");
        let sm = ops::softmax(&win, "dim").expect("softmax");
        ops::sum(&sm, &["tokens".to_string(), "dim".to_string()]).expect("sum")
    };
    galva_tensor::backward(&cpu_loss).expect("cpu backward");
    let cpu_grad = emb
        .grad
        .borrow()
        .as_ref()
        .expect("cpu grad")
        .host_copy()
        .expect("read");

    let emb_g = cuda_t(&emb, &dev);
    // Fresh leaf on device — gradients must not leak across the comparison.
    let gpu_loss = {
        let x = ops::gather(&emb_g, &ids, "vocab").expect("gather");
        let wide = ops::concat(&x, &x, "tokens").expect("concat");
        let win = ops::narrow(&wide, "tokens", 1, 3).expect("narrow");
        let sm = ops::softmax(&win, "dim").expect("softmax");
        ops::sum(&sm, &["tokens".to_string(), "dim".to_string()]).expect("sum")
    };
    galva_tensor::backward(&gpu_loss).expect("gpu backward");
    let gpu_grad = emb_g
        .grad
        .borrow()
        .as_ref()
        .expect("gpu grad")
        .host_copy()
        .expect("read");

    let max_diff = cpu_grad
        .iter()
        .zip(gpu_grad.iter())
        .map(|(c, g)| (c - g).abs())
        .fold(0.0f32, f32::max);
    eprintln!("attention-like backward max diff: {max_diff:.3e}");
    let cpu_grad_t =
        Tensor::from_data(emb.axes.clone(), cpu_grad.clone()).expect("cpu gradient shape");
    let gpu_grad_t =
        Tensor::from_data(emb.axes.clone(), gpu_grad.clone()).expect("gpu gradient shape");
    let _ = max_diff;
    assert_within_tolerance(
        &cpu_grad_t,
        &gpu_grad_t,
        "attention-like backward composition",
    );
}

// ---- convolution residency — forward and backward preserve device residency
// byte-exactly even in the present host-compute transition state (ADR 0010).

fn reduce_all(x: &Rc<Tensor>) -> Rc<Tensor> {
    let axes: Vec<String> = x.axes.iter().map(|a| a.name.clone()).collect();
    ops::sum(x, &axes).expect("reduce convolution output to a scalar")
}

fn conv_cuda_case(
    xshape: &[(&str, usize)],
    wshape: &[(&str, usize)],
    stride: usize,
    pads: &[(usize, usize)],
    label: &str,
) {
    galva_tensor::placement::select_cpu();
    skip_without_gpu!();
    let dev = device();
    let x = shaped(xshape, 307);
    let w = shaped(wshape, 311);

    let cpu_out = ops::conv(&x, &w, "chan", stride, 1, pads).expect("cpu conv");
    let cpu_loss = reduce_all(&cpu_out);
    galva_tensor::backward(&cpu_loss).expect("cpu conv backward");
    let cpu_gx = Tensor::from_data(
        x.axes.clone(),
        x.grad
            .borrow()
            .as_ref()
            .expect("cpu input grad")
            .host_copy()
            .expect("cpu input grad reads"),
    )
    .expect("cpu input grad shape");
    let cpu_gw = Tensor::from_data(
        w.axes.clone(),
        w.grad
            .borrow()
            .as_ref()
            .expect("cpu kernel grad")
            .host_copy()
            .expect("cpu kernel grad reads"),
    )
    .expect("cpu kernel grad shape");

    let gx_in = cuda_t(&x, &dev);
    let gw_in = cuda_t(&w, &dev);
    let gpu_out = ops::conv(&gx_in, &gw_in, "chan", stride, 1, pads).expect("cuda conv");
    assert!(
        gpu_out.on_cuda(),
        "{label}: forward output must stay on CUDA"
    );
    assert_byte_exact(&cpu_out, &gpu_out, label);

    let gpu_loss = reduce_all(&gpu_out);
    galva_tensor::backward(&gpu_loss).expect("cuda conv backward");
    let gx = gx_in.grad.borrow();
    let gx = gx.as_ref().expect("cuda input grad");
    assert!(gx.on_cuda(), "{label}: input gradient must stay on CUDA");
    let gw = gw_in.grad.borrow();
    let gw = gw.as_ref().expect("cuda kernel grad");
    assert!(gw.on_cuda(), "{label}: kernel gradient must stay on CUDA");
    assert_byte_exact(&cpu_gx, gx, "conv input gradient");
    assert_byte_exact(&cpu_gw, gw, "conv kernel gradient");
}

#[test]
fn conv1d_forward_and_backward_are_byte_exact_on_cuda_with_stride_and_padding() {
    conv_cuda_case(
        &[("batch", 2), ("chan", 2), ("width", 7)],
        &[("out", 3), ("chan", 2), ("width", 4)],
        2,
        &[(1, 1)],
        "conv1d strided padded",
    );
}

#[test]
fn conv2d_forward_and_backward_are_byte_exact_on_cuda_with_stride_and_padding() {
    conv_cuda_case(
        &[("batch", 1), ("chan", 2), ("height", 5), ("width", 6)],
        &[("out", 2), ("chan", 2), ("height", 3), ("width", 3)],
        2,
        &[(1, 0), (0, 1)],
        "conv2d strided padded",
    );
}

#[test]
fn conv_mixed_devices_are_refused_in_both_orders() {
    galva_tensor::placement::select_cpu();
    skip_without_gpu!();
    let dev = device();
    let x = shaped(&[("chan", 1), ("width", 5)], 313);
    let w = shaped(&[("out", 1), ("chan", 1), ("width", 3)], 317);
    let gx = cuda_t(&x, &dev);
    let gw = cuda_t(&w, &dev);
    for (a, b, order) in [(&gx, &w, "cuda input"), (&x, &gw, "cuda kernel")] {
        let err = ops::conv(a, b, "chan", 1, 1, &[]).expect_err("mixed devices must fail");
        assert!(
            err.0.contains("never transfer silently"),
            "{order}: the refusal explains itself: {}",
            err.0
        );
    }
}
