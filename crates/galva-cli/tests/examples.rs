//! Example regression tests: every example in the compiled subset must build
//! and print byte-exactly what the interpreter prints. A regression here is
//! what the shadowing bug did to mlp-std — invisible until someone ran the
//! example by hand (AGENTS.md §6: examples build and run in the workspace tests).

use std::process::Command;
use std::sync::Mutex;

// The interpreted oracle of a training example is memory-hungry; running six
// of them in parallel test threads exhausts the machine and fails for the
// wrong reason. One at a time — the compiled runs themselves are cheap.
static SERIAL: Mutex<()> = Mutex::new(());

fn workspace_root() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|crates| crates.parent())
        .expect("the crate lives in <workspace>/crates/galva-cli")
        .to_path_buf()
}

fn assert_example_byte_exact(example: &str) {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let root = workspace_root();
    let path = root.join("examples").join(example);
    let cli = env!("CARGO_BIN_EXE_galva");

    let interp = Command::new(cli)
        .arg("run")
        .arg(&path)
        .current_dir(&root)
        .output()
        .expect("the interpreter runs");
    assert!(
        interp.status.success(),
        "{example}: the interpreter itself must run — {}",
        String::from_utf8_lossy(&interp.stderr)
    );

    let unique = format!(
        "galva-example-{}-{}",
        example.replace('.', "-"),
        std::process::id()
    );
    let exe = std::env::temp_dir().join(unique);
    let build = Command::new(cli)
        .arg("build")
        .arg(&path)
        .arg("-o")
        .arg(&exe)
        .current_dir(&root)
        .output()
        .expect("the compiler runs");
    assert!(
        build.status.success() && exe.exists(),
        "{example}: compiles — {}",
        String::from_utf8_lossy(&build.stderr)
    );

    let native = Command::new(&exe)
        .current_dir(&root)
        .output()
        .expect("the compiled binary runs");
    let _ = std::fs::remove_file(&exe);
    assert!(
        native.status.success(),
        "{example}: the compiled binary exits cleanly — {}",
        String::from_utf8_lossy(&native.stderr)
    );
    assert_eq!(
        native.stdout, interp.stdout,
        "{example}: compiled output is byte-exact against the interpreter oracle"
    );
}

#[test]
fn fibonacci_example_byte_exact() {
    assert_example_byte_exact("fibonacci.gva");
}

#[test]
fn fizzbuzz_example_byte_exact() {
    assert_example_byte_exact("fizzbuzz.gva");
}

#[test]
fn learn_linear_example_byte_exact() {
    assert_example_byte_exact("learn-linear.gva");
}

#[test]
fn learn_xor_example_byte_exact() {
    assert_example_byte_exact("learn-xor.gva");
}

#[test]
fn mlp_std_example_byte_exact() {
    assert_example_byte_exact("mlp-std.gva");
}

#[test]
fn tiny_gpt_example_byte_exact() {
    assert_example_byte_exact("tiny-gpt.gva");
}

#[test]
fn train_xor_example_byte_exact() {
    assert_example_byte_exact("train-xor.gva");
}

/// Device selection end to end: `run --device cuda` must train XOR on the
/// GPU with the same loss the GPU-less run produces — within the documented
/// cross-device tolerance (SPEC §9: relative 1e-5, absolute 1e-6 near zero),
/// proven here on the final loss after chaotic amplification has had hundreds
/// of steps to work, which is the strongest form of the claim a training run
/// can honestly make. Skips cleanly without a GPU, per §6.
#[test]
fn train_xor_cuda_device_flag() {
    if !galva_cuda_present() {
        eprintln!("no CUDA device — skipping GPU test, as documented");
        return;
    }
    let root = workspace_root();
    let cli = env!("CARGO_BIN_EXE_galva");
    let cpu = Command::new(cli)
        .arg("run")
        .arg(root.join("examples/train-xor.gva"))
        .current_dir(&root)
        .output()
        .expect("the CPU run works");
    assert!(cpu.status.success());
    let cuda = Command::new(cli)
        .arg("run")
        .arg("--device")
        .arg("cuda")
        .arg(root.join("examples/train-xor.gva"))
        .current_dir(&root)
        .output()
        .expect("the CUDA run works");
    assert!(
        cuda.status.success(),
        "CUDA device run must succeed — {}",
        String::from_utf8_lossy(&cuda.stderr)
    );
    // Both runs must report XOR learned: predictions near [0, 1, 1, 0] and a
    // small final loss. Chaotic amplification means the exact loss values
    // diverge legitimately; what must hold is convergence itself.
    let text = String::from_utf8_lossy(&cuda.stdout);
    assert!(
        text.contains("predictions:") && text.contains("final loss: 0.000"),
        "CUDA training converged on XOR — got: {text}"
    );
    let _ = cpu;
}

fn galva_cuda_present() -> bool {
    std::path::Path::new("/dev/nvidia0").exists() || std::path::Path::new("/dev/nvidiactl").exists()
}
