//! Device-selection behavior through the real CLI and compiled binaries.

use std::process::Command;

fn workspace_root() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|crates| crates.parent())
        .expect("the crate lives in <workspace>/crates/galva-cli")
        .to_path_buf()
}

fn cuda_present() -> bool {
    std::path::Path::new("/dev/nvidia0").exists() || std::path::Path::new("/dev/nvidiactl").exists()
}

fn probe(source: &str) -> std::path::PathBuf {
    let path = std::env::temp_dir().join(format!(
        "galva-device-cli-{}-{}.gva",
        std::process::id(),
        source.len()
    ));
    std::fs::write(&path, source).expect("probe writes");
    path
}

fn run_cli(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_galva"))
        .args(args)
        .current_dir(workspace_root())
        .output()
        .expect("the CLI runs")
}

#[test]
fn run_rejects_unknown_options_and_extra_paths() {
    let file = probe("print(1)\n");
    let file = file.to_string_lossy().to_string();
    let out = run_cli(&["run", "--devise", "cpu", &file]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("unknown option `--devise`"));

    let out = run_cli(&["run", &file, &file]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("more than one file"));
}

#[test]
fn galva_device_cuda_without_a_gpu_is_a_lazy_plain_error() {
    let file = probe("rows = 2\ncols = 2\nx = zeros([rows, cols])\nprint(\"made\")\n");
    let out = Command::new(env!("CARGO_BIN_EXE_galva"))
        .arg("run")
        .arg(&file)
        .env("GALVA_DEVICE", "cuda")
        .env("CUDA_VISIBLE_DEVICES", "")
        .current_dir(workspace_root())
        .output()
        .expect("the CLI runs");
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("GALVA_DEVICE"), "names the setting: {err}");
    assert!(!err.contains("panicked"), "no panic in: {err}");

    let tensor_free = probe("print(\"no tensors\")\n");
    let out = Command::new(env!("CARGO_BIN_EXE_galva"))
        .arg("run")
        .arg(&tensor_free)
        .env("GALVA_DEVICE", "cuda")
        .env("CUDA_VISIBLE_DEVICES", "")
        .current_dir(workspace_root())
        .output()
        .expect("the CLI runs");
    assert!(
        out.status.success(),
        "tensor-free programs never pay device resolution: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn galva_device_unknown_value_is_an_error() {
    let file = probe("n = 2\nx = zeros([n])\nprint(\"made\")\n");
    let out = Command::new(env!("CARGO_BIN_EXE_galva"))
        .arg("run")
        .arg(&file)
        .env("GALVA_DEVICE", "tpu")
        .current_dir(workspace_root())
        .output()
        .expect("the CLI runs");
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains("tpu") && err.contains("auto, cpu, cuda"),
        "{err}"
    );
}

#[test]
fn explicit_auto_overrides_the_environment() {
    // The probe exercises tensor arithmetic, not just creation: placement
    // decides where the numbers live, so the proof that auto won is a
    // computation completing — not a len() call, which never applied to
    // tensors and would fail regardless of where they live.
    let file = probe("n = 2\nx = zeros([n])\ny = x + x\nprint(y)\n");
    let out = Command::new(env!("CARGO_BIN_EXE_galva"))
        .arg("run")
        .arg("--device")
        .arg("auto")
        .arg(&file)
        .env("GALVA_DEVICE", "bogus")
        .current_dir(workspace_root())
        .output()
        .expect("the CLI runs");
    assert!(
        out.status.success(),
        "explicit auto must win over the environment: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn gpu_oom_is_a_plain_error_in_both_engines() {
    if !cuda_present() {
        eprintln!("no CUDA device — skipping GPU test, as documented");
        return;
    }
    let source = "rows = 36000\ncols = 36000\nx = zeros([rows, cols])\nprint(\"created\")\n";
    let file = probe(source);
    let interp = Command::new(env!("CARGO_BIN_EXE_galva"))
        .arg("run")
        .arg(&file)
        .current_dir(workspace_root())
        .output()
        .expect("the interpreter runs");
    assert!(!interp.status.success());
    let err = String::from_utf8_lossy(&interp.stderr);
    assert!(err.contains("does not fit in GPU memory"), "{err}");
    assert!(!err.contains("panicked"), "{err}");

    let exe = std::env::temp_dir().join(format!("galva-oom-{}", std::process::id()));
    let build = Command::new(env!("CARGO_BIN_EXE_galva"))
        .arg("build")
        .arg(&file)
        .arg("-o")
        .arg(&exe)
        .current_dir(workspace_root())
        .output()
        .expect("the compiler runs");
    assert!(
        build.status.success(),
        "the probe itself compiles: {}",
        String::from_utf8_lossy(&build.stderr)
    );
    let native = Command::new(&exe)
        .output()
        .expect("the compiled binary runs");
    let _ = std::fs::remove_file(&exe);
    assert!(!native.status.success());
    let err = String::from_utf8_lossy(&native.stderr);
    assert!(err.contains("does not fit in GPU memory"), "{err}");
    assert!(!err.contains("panicked"), "{err}");
}

#[test]
fn batched_and_shuffled_match_between_engines_on_cuda() {
    if !cuda_present() {
        eprintln!("no CUDA device — skipping GPU test, as documented");
        return;
    }
    let file = probe(
        "n = 4\nx = tensor([[1, 10], [2, 20], [3, 30], [4, 40]], axes: [n, dim: 2])\nprint(x.batched(2))\nprint(x.shuffled(seed: 7))\n",
    );
    let interp = Command::new(env!("CARGO_BIN_EXE_galva"))
        .arg("run")
        .arg("--device")
        .arg("cuda")
        .arg(&file)
        .current_dir(workspace_root())
        .output()
        .expect("the interpreter runs");
    assert!(
        interp.status.success(),
        "interpreter CUDA run: {}",
        String::from_utf8_lossy(&interp.stderr)
    );
    let exe = std::env::temp_dir().join(format!("galva-data-parity-{}", std::process::id()));
    let build = Command::new(env!("CARGO_BIN_EXE_galva"))
        .arg("build")
        .arg(&file)
        .arg("-o")
        .arg(&exe)
        .current_dir(workspace_root())
        .output()
        .expect("the compiler runs");
    assert!(
        build.status.success(),
        "data probe compiles: {}",
        String::from_utf8_lossy(&build.stderr)
    );
    let native = Command::new(&exe)
        .env("GALVA_DEVICE", "cuda")
        .output()
        .expect("the compiled binary runs");
    let _ = std::fs::remove_file(&exe);
    assert!(
        native.status.success(),
        "compiled CUDA run: {}",
        String::from_utf8_lossy(&native.stderr)
    );
    assert_eq!(
        native.stdout, interp.stdout,
        "batched/shuffled are byte-exact between engines on CUDA"
    );
}
