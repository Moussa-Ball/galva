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
