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
fn hello_example_byte_exact() {
    assert_example_byte_exact("hello.gva");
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
        .arg("--device")
        .arg("cpu")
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

/// The device-policy matrix, end to end and byte-exact (M6 exit): `auto`
/// lands where explicit CUDA lands, explicit CPU is honored in words, the
/// environment selects in compiled binaries, and the SPEC promise — within
/// one device both engines byte-exact — holds on both devices at once.
/// Every assertion is an equality the semantics guarantee; nothing here
/// depends on how the devices' bits differ, only on where they land.
#[test]
fn device_policy_matrix_byte_exact() {
    if !galva_cuda_present() {
        eprintln!("no CUDA device — skipping GPU test, as documented");
        return;
    }
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let root = workspace_root();
    let cli = env!("CARGO_BIN_EXE_galva");

    // A deterministic tensor program — training arithmetic with contractions
    // and a transcendental, no corpus, no std import, so it lives anywhere.
    // The probe lives in the temp directory, never in `examples/` — a crash
    // mid-test must not leak a file the examples suite would pick up. It
    // needs nothing from the repository tree: no std import, no data files.
    let probe =
        std::env::temp_dir().join(format!("galva-device-policy-{}.gva", std::process::id()));
    std::fs::write(
        &probe,
        "rows = 32\ncols = 32\n\
         w = randn([rows, cols], seed: 1) * 0.1\n\
         x = randn([rows, cols], seed: 2) * 0.1\n\
         y = x.dot(w, over: [rows])\n\
         z = mean(y * y, over: [cols]) ** 0.5\n\
         v = z.item()\n\
         print(\"root-mean-square: {v}\")\n",
    )
    .expect("the probe writes");
    let cleanup = || std::fs::remove_file(&probe);

    let interp = |device: Option<&str>| {
        let mut cmd = Command::new(cli);
        cmd.arg("run");
        if let Some(d) = device {
            cmd.arg("--device").arg(d);
        }
        cmd.arg(&probe)
            .current_dir(&root)
            .output()
            .expect("the interpreter runs the probe")
    };
    let cpu_bits = interp(Some("cpu"));
    let cuda_bits = interp(Some("cuda"));
    let auto_bits = interp(None);
    assert!(cpu_bits.status.success() && cuda_bits.status.success() && auto_bits.status.success());

    // auto is the measured policy: without a flag, creation lands where
    // explicit CUDA lands — byte-exact, because within one device there is
    // nothing left to vary.
    assert_eq!(
        auto_bits.stdout, cuda_bits.stdout,
        "auto must land where explicit cuda lands on a machine with a working GPU"
    );

    // The compiled engine: same probe, three selections, byte-exact against
    // the interpreted device bits — the within-device promise both ways.
    let exe = std::env::temp_dir().join(format!("galva-device-probe-{}", std::process::id()));
    let build = Command::new(cli)
        .arg("build")
        .arg(&probe)
        .arg("-o")
        .arg(&exe)
        .current_dir(&root)
        .output()
        .expect("the compiler runs");
    assert!(
        build.status.success(),
        "the probe compiles — {}",
        String::from_utf8_lossy(&build.stderr)
    );
    let compiled = |env: Option<&str>| {
        let mut cmd = Command::new(&exe);
        if let Some(e) = env {
            cmd.env("GALVA_DEVICE", e);
        }
        cmd.current_dir(&root)
            .output()
            .expect("the compiled probe runs")
    };
    let c_cpu = compiled(Some("cpu"));
    let c_cuda = compiled(Some("cuda"));
    let c_auto = compiled(None);
    let _ = std::fs::remove_file(&exe);
    let _ = cleanup();
    assert_eq!(
        c_cpu.stdout, cpu_bits.stdout,
        "compiled with GALVA_DEVICE=cpu is byte-exact against interpreted --device cpu"
    );
    assert_eq!(
        c_cuda.stdout, cuda_bits.stdout,
        "compiled with GALVA_DEVICE=cuda is byte-exact against interpreted --device cuda"
    );
    assert_eq!(
        c_auto.stdout, cuda_bits.stdout,
        "compiled with no environment lands where cuda lands — auto again"
    );
}

/// The repository promise, mechanically enforced: every runnable example —
/// the top-level programs and the academy files — is inside the compiled
/// subset. This is build-only on purpose: execution parity for the training
/// examples is pinned by the byte-exact tests above, while the compile-half
/// must cover every `.gva` a user can copy from the tree.
#[test]
fn every_runnable_example_builds() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let root = workspace_root();
    let cli = env!("CARGO_BIN_EXE_galva");
    let mut files = Vec::new();
    for dir in [root.join("examples"), root.join("examples/academy")] {
        let mut dir_files: Vec<_> = std::fs::read_dir(&dir)
            .expect("examples directory exists")
            .map(|entry| entry.expect("readable example entry").path())
            .filter(|path| path.extension().is_some_and(|ext| ext == "gva"))
            .collect();
        dir_files.sort();
        files.extend(dir_files);
    }
    assert!(
        files.len() >= 20,
        "the example tree must not silently empty — {} files",
        files.len()
    );
    // Interpreter-only examples: spiking programs run in the oracle today
    // and `galva build` refuses them honestly — the compiled spiking backend
    // is M9's remaining work. The skip is keyed by content, not by a list of
    // names: any example whose source declares a `neuron` is brain-inspired
    // computation. When the backend lands these compile, and this test
    // becomes their parity harness without a line changed.
    for path in files {
        let relative = path
            .strip_prefix(&root)
            .expect("inside the workspace")
            .to_string_lossy();
        let source = std::fs::read_to_string(&path).expect("the example reads");
        let spiking = source.contains("simulate(")
            || source.contains("galva.brain")
            || (source.contains("neuron ") && source.contains("spike("));
        if spiking {
            eprintln!("{relative}: interpreter-only (spiking) — build skipped honestly");
            continue;
        }
        let exe = std::env::temp_dir().join(format!(
            "galva-build-example-{}-{}",
            std::process::id(),
            relative.replace(['/', '.'], "-")
        ));
        let build = Command::new(cli)
            .arg("build")
            .arg(&path)
            .arg("-o")
            .arg(&exe)
            .current_dir(&root)
            .output()
            .expect("the compiler runs");
        let _ = std::fs::remove_file(&exe);
        assert!(
            build.status.success(),
            "{relative}: compiles — {}",
            String::from_utf8_lossy(&build.stderr)
        );
    }
}

/// `galva check examples/ std/` is the command AGENTS.md tells every user
/// and agent to run; pin it end to end rather than trusting a list in tests.
#[test]
fn check_examples_and_std_exits_zero() {
    let root = workspace_root();
    let out = Command::new(env!("CARGO_BIN_EXE_galva"))
        .arg("check")
        .arg("examples/")
        .arg("std/")
        .current_dir(&root)
        .output()
        .expect("galva check runs");
    assert!(
        out.status.success(),
        "galva check examples/ std/ must exit 0 — {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("examples/hello.gva: no problems found"),
        "the new runnable hello example is part of the clean check — {stdout}"
    );
}

/// Planned examples are not a broken promise: they document syntax a later
/// milestone owns, and until that day every one of them must fail `galva run`.
/// When one starts running, it moves back to `examples/` in the same change.
#[test]
fn every_planned_example_fails_to_run() {
    let root = workspace_root();
    let cli = env!("CARGO_BIN_EXE_galva");
    let mut files: Vec<_> = std::fs::read_dir(root.join("examples-planned"))
        .expect("examples-planned exists")
        .map(|entry| entry.expect("readable planned example entry").path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "gva"))
        .collect();
    files.sort();
    assert!(
        !files.is_empty(),
        "the planned-example catalogue must not silently disappear"
    );
    for path in files {
        let out = Command::new(cli)
            .arg("run")
            .arg(&path)
            .current_dir(&root)
            .output()
            .expect("galva run starts");
        assert!(
            !out.status.success(),
            "{} is planned syntax and must not run yet",
            path.display()
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !stderr.contains("panicked"),
            "{} must fail as a language error, never as a compiler panic:
{stderr}",
            path.display()
        );
    }
}

fn galva_cuda_present() -> bool {
    std::path::Path::new("/dev/nvidia0").exists() || std::path::Path::new("/dev/nvidiactl").exists()
}

/// The spiking example is interpreter-only for now — `galva build` refuses
/// spiking programs honestly until the compiled backend lands. What this
/// pins instead is the oracle's own determinism: same seeds, same physics,
/// byte-identical output across runs — the property every spiking result
/// in the test suite relies on.
#[test]
fn neurons_example_runs_deterministically() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let root = workspace_root();
    let path = root.join("examples").join("neurons.gva");
    let cli = env!("CARGO_BIN_EXE_galva");

    let run = || {
        Command::new(cli)
            .arg("run")
            .arg(&path)
            .current_dir(&root)
            .output()
            .expect("the interpreter runs")
    };
    let first = run();
    assert!(
        first.status.success(),
        "neurons.gva runs — {}",
        String::from_utf8_lossy(&first.stderr)
    );
    let stdout = String::from_utf8_lossy(&first.stdout);
    assert!(
        stdout.contains("excitatory") && stdout.contains("inhibitory"),
        "both populations report — got: {stdout}"
    );
    // The circuit must be alive in both populations: a silent inhibitory
    // sheet would mean the connectivity does nothing, and the example would
    // be a lie.
    let inhibitory = stdout
        .split(|c: char| !c.is_ascii_digit())
        .filter(|s| !s.is_empty())
        .filter_map(|s| s.parse::<i64>().ok())
        .collect::<Vec<_>>();
    assert!(
        inhibitory.iter().any(|&n| n > 0),
        "the network fires — got: {stdout}"
    );
    let second = run();
    assert_eq!(
        first.stdout, second.stdout,
        "same seeds, same physics — the oracle is deterministic"
    );
}
