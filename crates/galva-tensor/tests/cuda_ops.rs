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
fn assert_byte_exact(cpu: &Rc<Tensor>, gpu_result: &Rc<Tensor>, label: &str) {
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
    skip_without_gpu!();
    let dev = device();
    let a = shaped(&[("batch", 1), ("dim", 5)], 17);
    let b = shaped(&[("batch", 3), ("dim", 5)], 23);
    let cpu = ops::mul(&a, &b).expect("cpu size-one broadcast");
    let (ga, gb) = cuda_pair(&a, &b, &dev);
    let gpu = ops::mul(&ga, &gb).expect("cuda size-one broadcast");
    assert_byte_exact(&cpu, &gpu, "size-one broadcast");

    // Rank-0 against rank-2 — the scalar case through the same machinery.
    let scalar = Tensor::scalar(2.5);
    let cpu = ops::mul(&b, &scalar).expect("cpu scalar mul");
    let gb2 = to_cuda(&b, &dev).expect("b again");
    let gs = to_cuda(&scalar, &dev).expect("scalar moves");
    let gpu = ops::mul(&gb2, &gs).expect("cuda scalar mul");
    assert_byte_exact(&cpu, &gpu, "scalar operand");
}

#[test]
fn multi_block_launches_cover_every_element() {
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

fn assert_within_tolerance(cpu: &Rc<Tensor>, gpu_result: &Rc<Tensor>, label: &str) {
    assert_eq!(cpu.axes, gpu_result.axes, "{label}: axes must match");
    let expected = cpu.cpu();
    let got = gpu_result.host_copy().expect("result reads back");
    assert_eq!(expected.len(), got.len(), "{label}: lengths");
    for (i, (&e, &g)) in expected.iter().zip(got.iter()).enumerate() {
        let rel = if e.abs() > 1e-6 {
            ((g - e) / e).abs()
        } else {
            (g - e).abs()
        };
        assert!(
            rel <= 1e-5,
            "{label}: element {i} differs beyond tolerance — cpu {e}, gpu {g}"
        );
    }
}

#[test]
fn matmul_matches_cpu_within_documented_tolerance() {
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
