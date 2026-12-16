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
