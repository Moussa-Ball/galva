//! CUDA infrastructure tests — GPU-skip discipline per AGENTS.md §6: every test
//! passes trivially on GPU-less machines with an audible note, and runs for real
//! on the dev machine. Never hard-code the device: presence decides, not names.

use galva_cuda::{CudaDevice, KernelArg, cublas_version, device_count, is_available, kernels};

macro_rules! skip_without_gpu {
    () => {
        if !is_available() {
            eprintln!("skipping — no CUDA device on this machine");
            return;
        }
    };
}

#[test]
fn device_enumerates_with_real_information() {
    skip_without_gpu!();
    assert!(
        device_count() >= 1,
        "a present driver reports at least one device"
    );
    let device = CudaDevice::open(0).expect("device 0 opens when count says it exists");
    assert!(!device.name().is_empty(), "the device has a name");
    let (major, minor) = device.compute_capability();
    assert!(
        major >= 7,
        "Galva's PTX inventory targets sm_75+ — this machine reports {major}.{minor}"
    );
    eprintln!(
        "device: {}, compute capability {}.{}, {} device(s)",
        device.name(),
        major,
        minor,
        device_count()
    );
}

#[test]
fn memory_roundtrips_byte_exact() {
    skip_without_gpu!();
    let device = CudaDevice::open(0).expect("device opens");
    let data: Vec<u8> = (0..4096u32).map(|i| (i * 31 % 251) as u8).collect();
    let buf = device.alloc(data.len()).expect("4 KiB allocation");
    buf.copy_from_host(&data).expect("host-to-device copy");
    let back = buf.copy_to_host().expect("device-to-host copy");
    assert_eq!(data, back, "device memory round-trips byte-exact");
}

#[test]
fn copy_from_host_rejects_size_mismatch() {
    skip_without_gpu!();
    let device = CudaDevice::open(0).expect("device opens");
    let buf = device.alloc(64).expect("allocation");
    let err = buf
        .copy_from_host(&[0u8; 32])
        .expect_err("size mismatch is an error");
    assert!(
        err.message.contains("sizes must match"),
        "the error says why: {}",
        err.message
    );
}

#[test]
fn fill_kernel_runs_end_to_end() {
    skip_without_gpu!();
    let device = CudaDevice::open(0).expect("device opens");
    let module = device
        .load_ptx(kernels::FILL_F32)
        .expect("the driver JIT accepts the fill kernel");
    let kernel = module
        .kernel("fill_f32")
        .expect("the kernel exists by that exact name");

    let n: u32 = 1000;
    let buf = device.alloc(n as usize * 4).expect("allocation");
    // Zero it from the host first so success is attributable to the kernel.
    buf.copy_from_host(&vec![0u8; n as usize * 4])
        .expect("zeroing copy");
    let value: f32 = 3.5;
    kernel
        .launch(
            n.div_ceil(128),
            128,
            &[
                KernelArg::U64(buf.device_ptr()),
                KernelArg::F32(value),
                KernelArg::U32(n),
            ],
        )
        .expect("launch");
    device.synchronize().expect("synchronize");

    let back = buf.copy_to_host().expect("readback");
    let floats: Vec<f32> = back
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    assert_eq!(floats.len(), n as usize);
    assert!(
        floats.iter().all(|&x| x == value),
        "every element is exactly {value} — first wrong at {:?}",
        floats.iter().position(|&x| x != value)
    );
}

#[test]
fn invalid_ptx_is_rejected_with_the_drivers_words() {
    skip_without_gpu!();
    let device = CudaDevice::open(0).expect("device opens");
    let result =
        device.load_ptx(".version 8.0\n.target sm_75\n.visible .entry broken( { syntax error");
    let err = match result {
        Ok(_) => panic!("malformed PTX must not load"),
        Err(e) => e,
    };
    assert!(
        err.what.contains("PTX rejected"),
        "the failure names what happened: {}",
        err.what
    );
}

#[test]
fn cublas_loads_and_reports_a_version() {
    skip_without_gpu!();
    let version = cublas_version().expect("cuBLAS loads on a machine that has it");
    assert!(
        version >= 12000,
        "CUDA 12 cuBLAS reports >= 12000, got {version}"
    );
    eprintln!("cuBLAS version: {version}");
}
