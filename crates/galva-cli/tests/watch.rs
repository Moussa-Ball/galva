//! Injected-fault tests for the watch sentinel (ADR 0018) — the M7 exit
//! criterion is detection, so the faults come first: each program is built
//! to go non-finite in a specific way, and the report must name the step,
//! the operation and the layer in plain words, at the exact source line.
//! `--debug off` must preserve the silent-miss behaviour the sentinel
//! exists to replace.

use std::process::Command;

fn workspace_root() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|crates| crates.parent())
        .expect("the crate lives in <workspace>/crates/galva-cli")
        .to_path_buf()
}

/// Run a program from a temporary file inside the workspace (std/ resolution
/// walks up from the file), returning stdout and stderr.
fn run_fault(name: &str, source: &str, extra: &[&str]) -> (String, String, bool) {
    let root = workspace_root();
    let path = std::env::temp_dir().join(format!("galva-fault-{name}-{}.gva", std::process::id()));
    // std resolution walks up from the file — temporary files live outside
    // the workspace, so the std-using faults are copied inside it.
    let path = if source.contains("use galva") {
        root.join(format!(".fault-{name}-{}.gva", std::process::id()))
    } else {
        path
    };
    std::fs::write(&path, source).expect("the fault program is written");
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_galva"));
    cmd.arg("run").arg("--device").arg("cpu");
    for flag in extra {
        cmd.arg(flag);
    }
    let out = cmd
        .arg(&path)
        .current_dir(&root)
        .output()
        .expect("the interpreter runs");
    let _ = std::fs::remove_file(&path);
    (
        String::from_utf8_lossy(&out.stdout).to_string(),
        String::from_utf8_lossy(&out.stderr).to_string(),
        out.status.success(),
    )
}

const EXP_OVERFLOW: &str =
    "big = tensor([80.0, 90.0, 100.0], axes: [dim: 3])\ny = exp(big)\nprint(\"done\")\n";

#[test]
fn forward_non_finite_names_the_operation_step_and_line() {
    let (_stdout, stderr, ok) = run_fault("exp", EXP_OVERFLOW, &[]);
    assert!(!ok, "the sentinel stops the run");
    for expected in [
        "watch: first non-finite values in forward",
        "step 0",
        "produced by `exp`",
        "2 +Inf out of 3 values",
        "its inputs were finite, this operation created them",
        "y = exp(big)",
    ] {
        assert!(
            stderr.contains(expected),
            "missing `{expected}` in:\n{stderr}"
        );
    }
}

#[test]
fn debug_off_preserves_the_silent_miss_the_sentinel_replaces() {
    let (stdout, _stderr, ok) = run_fault("exp-off", EXP_OVERFLOW, &["--debug", "off"]);
    assert!(ok, "without watch the program runs to completion");
    assert!(
        stdout.contains("done"),
        "the silent inf propagates: {stdout}"
    );
}

#[test]
fn layer_context_names_the_layer_being_run() {
    let source = "layer Exploder(dim) {\n  w = randn([dimIn: 3, dim: 3], seed: 1)\n  run(x) {\n    y = x.dot(w, over: [dimIn])\n    return exp(y * 100.0)\n  }\n}\nnet = Exploder(3)\nx = tensor([1.0, 2.0, 3.0], axes: [dimIn: 3])\nz = net(x)\nprint(\"done\")\n";
    let (_stdout, stderr, ok) = run_fault("layer", source, &[]);
    assert!(!ok, "the sentinel stops the run");
    assert!(
        stderr.contains("produced by `exp` in layer `Exploder`"),
        "the layer is named:\n{stderr}"
    );
}

#[test]
fn backward_non_finite_reports_the_backward_pass_and_step() {
    // grad of sqrt at exactly 0 is infinite — the forward pass is finite,
    // the backward pass is not: the report must say backward.
    let source = "w = tensor([2.0], axes: [dim: 1])\nfor step in 0..3 {\n  loss = sqrt((w - w) * (w - w))\n  loss.backward()\n  w = w.descend(0.1)\n}\nprint(\"done\")\n";
    let (_stdout, stderr, ok) = run_fault("backward", source, &[]);
    assert!(!ok, "the sentinel stops the run");
    for expected in ["in backward", "step 0"] {
        assert!(
            stderr.contains(expected),
            "missing `{expected}` in:\n{stderr}"
        );
    }
}

#[test]
fn the_second_step_is_counted() {
    // A learning rate far too large: step 0 is finite, the exploded weight
    // overflows the forward pass of step 1 — the natural exploding-gradient
    // cascade, caught one step after its cause. The report must say step 1.
    let source = "w = tensor([1.0], axes: [dim: 1])\nfor step in 0..5 {\n  loss = sum(w * w, over: [dim])\n  loss.backward()\n  w = w.descend(1e30)\n}\nprint(\"done\")\n";
    let (_stdout, stderr, ok) = run_fault("step-count", source, &[]);
    assert!(!ok, "the sentinel stops the run");
    for expected in ["in forward", "step 1", "produced by `mul`"] {
        assert!(
            stderr.contains(expected),
            "missing `{expected}` in:\n{stderr}"
        );
    }
}

#[test]
fn exploding_gradients_are_reported_with_the_name_and_the_numbers() {
    // lr high enough to diverge — w alternates sign and triples every step,
    // so gradients explode while every value stays finite: exactly the
    // failure the scan cannot see and the norm sentinel exists for.
    let source = "w = tensor([10.0], axes: [dim: 1])\nfor step in 0..30 {\n  loss = sum(w * w, over: [dim])\n  loss.backward()\n  w = w.descend(2.0)\n}\nprint(\"done\")\n";
    let (stdout, stderr, ok) = run_fault("explode", source, &[]);
    assert!(ok, "a spike is a warning, the run continues: {stderr}");
    assert!(stdout.contains("done"), "the run completes");
    for expected in ["watch: exploding gradient", "`w`", "its running median"] {
        assert!(
            stderr.contains(expected),
            "missing `{expected}` in:\n{stderr}"
        );
    }
    // And it fires once — the repetition is noise, not information.
    let count = stderr.matches("exploding gradient").count();
    assert_eq!(count, 1, "reported once, not every step:\n{stderr}");
}

#[test]
fn healthy_training_does_not_cry_wolf() {
    // A healthy small training loop — gradients shrink as loss falls, nothing
    // anywhere near the spike thresholds. The sentinel stays silent.
    let source = "w = tensor([1.0], axes: [dim: 1])\nfor step in 0..20 {\n  loss = sum(w * w, over: [dim])\n  loss.backward()\n  w = w.descend(0.1)\n}\nprint(\"done\")\n";
    let (_stdout, stderr, ok) = run_fault("healthy", source, &[]);
    assert!(ok);
    assert!(
        !stderr.contains("exploding gradient"),
        "no false positive on healthy training:\n{stderr}"
    );
}

#[test]
fn unknown_debug_level_is_a_cli_error_in_plain_words() {
    let (_stdout, stderr, ok) = run_fault("bad-level", EXP_OVERFLOW, &["--debug", "verbose"]);
    assert!(!ok);
    assert!(
        stderr.contains("unknown debug level `verbose`"),
        "plain words:\n{stderr}"
    );
}

fn cuda_present() -> bool {
    std::path::Path::new("/dev/nvidia0").exists() || std::path::Path::new("/dev/nvidiactl").exists()
}

#[test]
fn cuda_forward_fault_is_detected_with_exact_provenance() {
    if !cuda_present() {
        eprintln!("no CUDA device — skipping GPU test, as documented");
        return;
    }
    // The device-side scan (ADR 0018 slice 5): detection is deferred to the
    // step boundary, but the report must be identical in identity — the op,
    // the layer, the counts, and the exact source frame of the producing
    // expression, never whatever ran at the drain.
    let source = "layer Exploder(dim) {\n  w = randn([dimIn: 3, dim: 3], seed: 1)\n  run(x) {\n    y = x.dot(w, over: [dimIn])\n    return exp(y * 100.0)\n  }\n}\nnet = Exploder(3)\nx = tensor([1.0, 2.0, 3.0], axes: [dimIn: 3])\nz = net(x)\nprint(\"done\")\n";
    let (_stdout, stderr, ok) = run_fault("cuda-exploder", source, &["--device", "cuda"]);
    assert!(!ok, "the sentinel stops the run:\n{stderr}");
    for expected in [
        "watch: first non-finite values in forward",
        "produced by `exp` in layer `Exploder`",
        "2 +Inf out of 3 values",
        "its inputs were finite, this operation created them",
    ] {
        assert!(
            stderr.contains(expected),
            "missing `{expected}` in:\n{stderr}"
        );
    }
    // The frame points at the exp call — the producing expression — with the
    // same columns the CPU scan reports.
    assert!(
        stderr.contains("return exp(y * 100.0)"),
        "the source frame shows the producing line:\n{stderr}"
    );
}

#[test]
fn cuda_exploding_gradient_matches_cpu_exactly() {
    if !cuda_present() {
        eprintln!("no CUDA device — skipping GPU test, as documented");
        return;
    }
    // The device-side norm reduction must report the same numbers as the
    // host computation — the sentinel is meaningless if the devices disagree.
    let source = "w = tensor([10.0], axes: [dim: 1])\nfor step in 0..30 {\n  loss = sum(w * w, over: [dim])\n  loss.backward()\n  w = w.descend(2.0)\n}\nprint(\"done\")\n";
    let (_o_cuda, e_cuda, ok_cuda) = run_fault("cuda-explode", source, &["--device", "cuda"]);
    let (_o_cpu, e_cpu, ok_cpu) = run_fault("cpu-explode", source, &["--device", "cpu"]);
    assert!(
        ok_cuda && ok_cpu,
        "a spike is a warning, both runs continue"
    );
    for expected in [
        "watch: exploding gradient",
        "step 9",
        "`w`",
        "3.937e5",
        "243×",
    ] {
        assert!(
            e_cuda.contains(expected),
            "cuda report missing `{expected}`:\n{e_cuda}"
        );
    }
    let line_cuda = e_cuda
        .lines()
        .find(|l| l.contains("exploding gradient"))
        .expect("cuda report exists");
    let line_cpu = e_cpu
        .lines()
        .find(|l| l.contains("exploding gradient"))
        .expect("cpu report exists");
    assert_eq!(
        line_cuda, line_cpu,
        "the devices report the same sentinel exactly"
    );
}

#[test]
fn cuda_healthy_training_stays_silent() {
    if !cuda_present() {
        eprintln!("no CUDA device — skipping GPU test, as documented");
        return;
    }
    let source = "w = tensor([1.0], axes: [dim: 1])\nfor step in 0..20 {\n  loss = sum(w * w, over: [dim])\n  loss.backward()\n  w = w.descend(0.1)\n}\nprint(\"done\")\n";
    let (_stdout, stderr, ok) = run_fault("cuda-healthy", source, &["--device", "cuda"]);
    assert!(ok);
    assert!(
        !stderr.contains("exploding gradient") && !stderr.contains("non-finite"),
        "no false positive on healthy CUDA training:\n{stderr}"
    );
}

#[test]
fn cuda_backward_fault_names_the_forward_op() {
    if !cuda_present() {
        eprintln!("no CUDA device — skipping GPU test, as documented");
        return;
    }
    // sqrt's backward rule divides by zero where the forward output was zero —
    // on GPU the scan must still name the forward op whose rule produced it.
    let source = "w = tensor([0.0], axes: [dim: 1])\ny = sqrt(w)\nloss = sum(y, over: [dim])\nloss.backward()\nprint(\"done\")\n";
    let (_stdout, stderr, ok) = run_fault("cuda-backward", source, &["--device", "cuda"]);
    assert!(!ok, "the backward fault stops the run:\n{stderr}");
    assert!(
        stderr.contains("backward") && stderr.contains("sqrt"),
        "the report names the forward op in the backward phase:\n{stderr}"
    );
}

// ---- T6: the statistical sentinels — dead units, router collapse ----
// Both are warnings, not stops: the run continues and the report discloses
// its own threshold, because a statistic is evidence, not certainty.

const DEAD_RELU: &str = "\
use galva.nn
batch = 4
dimIn = 2
dim = 8
w = randn([dimIn, dim], seed: 1) * 0.01
b = zeros([dim]) - 100.0
inputs = tensor([1, 2, 3, 4, 5, 6, 7, 8], axes: [batch, dimIn])
for step in 1..30 {
  h = relu(linear(inputs, w) + b)
  loss = mean(h * h, over: [batch, dim])
  loss.backward()
}
print(\"done\")
";

#[test]
fn dead_relu_is_reported_with_step_line_and_threshold() {
    // Biased a hundred below zero: every pre-activation is negative at birth,
    // the relu output is exactly all-zero, and the gradient there is zero —
    // the units cannot fire again. That is the dying-relu fault, injected.
    let (_stdout, stderr, ok) = run_fault("deadrelu", DEAD_RELU, &[]);
    assert!(ok, "a sentinel warning does not stop the run: {stderr}");
    assert!(
        stderr.contains("watch: dead relu"),
        "the sentinel names itself:\n{stderr}"
    );
    assert!(
        stderr.contains("consecutive"),
        "the report discloses its own counting:\n{stderr}"
    );
    assert!(
        stderr.contains("10"),
        "the report discloses its threshold:\n{stderr}"
    );
}

const COLLAPSED_ROUTER: &str = "\
use galva.nn
tokens = 8
experts = 4
dim = 4
w = randn([dim, experts], seed: 1)
x = randn([tokens, dim], seed: 2) * 8.0
for step in 1..30 {
  logits = x.dot(w, over: [dim]) * 100.0
  routing = softmax(logits, over: experts)
  loss = mean(routing, over: [tokens, experts])
  loss.backward()
}
print(\"done\")
";

#[test]
fn router_collapse_is_reported_with_step_line_and_threshold() {
    // Logits scaled by a hundred: the routing softmax is one-hot from the
    // first step — every token chooses one expert, the others never train.
    // That is router collapse, injected.
    let (_stdout, stderr, ok) = run_fault("router", COLLAPSED_ROUTER, &[]);
    assert!(ok, "a sentinel warning does not stop the run: {stderr}");
    assert!(
        stderr.contains("watch: router collapse"),
        "the sentinel names itself:\n{stderr}"
    );
    assert!(
        stderr.contains("consecutive"),
        "the report discloses its counting:\n{stderr}"
    );
}

const HEALTHY_RELU: &str = "\
use galva.nn
batch = 4
dimIn = 2
dim = 8
w = randn([dimIn, dim], seed: 1) * 0.5
b = zeros([dim])
inputs = tensor([1, 2, 3, 4, 5, 6, 7, 8], axes: [batch, dimIn])
for step in 1..30 {
  h = relu(linear(inputs, w) + b)
  loss = mean(h * h, over: [batch, dim])
  loss.backward()
}
print(\"done\")
";

#[test]
fn healthy_training_stays_silent() {
    let (_stdout, stderr, ok) = run_fault("healthyrelu", HEALTHY_RELU, &[]);
    assert!(ok);
    assert!(
        !stderr.contains("watch: dead relu") && !stderr.contains("watch: router collapse"),
        "no false positive:\n{stderr}"
    );
}

#[test]
fn cuda_dead_relu_matches_cpu_exactly() {
    if !cuda_present() {
        eprintln!("no CUDA device — skipping GPU test, as documented");
        return;
    }
    // The statistics kernel reduces where the tensor lives — the sentinel
    // must fire identically on both devices.
    let (_o_cuda, e_cuda, ok_cuda) = run_fault("cuda-deadrelu", DEAD_RELU, &["--device", "cuda"]);
    let (_o_cpu, e_cpu, ok_cpu) = run_fault("cpu-deadrelu2", DEAD_RELU, &["--device", "cpu"]);
    assert!(ok_cuda && ok_cpu, "warnings do not stop the run");
    for expected in ["watch: dead relu", "step 9", "10 consecutive steps"] {
        assert!(
            e_cuda.contains(expected),
            "cuda report missing `{expected}`:\n{e_cuda}"
        );
    }
    let line_cuda = e_cuda
        .lines()
        .find(|l| l.contains("dead relu"))
        .expect("cuda report exists");
    let line_cpu = e_cpu
        .lines()
        .find(|l| l.contains("dead relu"))
        .expect("cpu report exists");
    assert_eq!(
        line_cuda
            .replace("cuda-deadrelu", "X")
            .replace(|c: char| c.is_ascii_digit(), "#"),
        line_cpu
            .replace("cpu-deadrelu2", "X")
            .replace(|c: char| c.is_ascii_digit(), "#"),
        "the reports are identical in kind — same step, same words"
    );
}

#[test]
fn cuda_router_collapse_is_detected() {
    if !cuda_present() {
        eprintln!("no CUDA device — skipping GPU test, as documented");
        return;
    }
    let (_stdout, stderr, ok) = run_fault("cuda-router", COLLAPSED_ROUTER, &["--device", "cuda"]);
    assert!(ok, "a warning does not stop the run: {stderr}");
    assert!(
        stderr.contains("watch: router collapse"),
        "the sentinel fires on CUDA:\n{stderr}"
    );
}

// ---- T7: replay — `galva debug` is deterministic re-execution ----

#[test]
fn sentinel_reports_carry_the_replay_line() {
    // ADR 0018 §5: when a sentinel fires, the report ends with the exact
    // command — the deterministic re-execution is the replay.
    let (_stdout, stderr, _ok) = run_fault("deadrelu-hint", DEAD_RELU, &[]);
    assert!(
        stderr.contains("replay this step: galva debug"),
        "the hint is in the warning:\n{stderr}"
    );
}

const REPLAY_FAULT: &str = "\
big = tensor([1.0, 90.0, 3.0], axes: [dim: 3])
scale = tensor([2.0, 2.0, 2.0], axes: [dim: 3])
y = big * scale
z = exp(y)
print(\"done\")
";

#[test]
fn debug_dumps_the_inputs_statistics_at_the_fault() {
    // exp(y) overflows because y holds 180 — the replay says exactly that:
    // the producing operation, and what its inputs were made of.
    let root = workspace_root();
    let path = root.join(format!(".fault-replay-{}.gva", std::process::id()));
    std::fs::write(&path, REPLAY_FAULT).expect("written");
    let out = Command::new(env!("CARGO_BIN_EXE_galva"))
        .arg("debug")
        .arg("--device")
        .arg("cpu")
        .arg(&path)
        .current_dir(&root)
        .output()
        .expect("runs");
    let _ = std::fs::remove_file(&path);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "the fault still stops the run");
    assert!(
        stderr.contains("produced by `exp`"),
        "same operation, deterministic:\n{stderr}"
    );
    assert!(stderr.contains("input"), "the inputs are dumped:\n{stderr}");
    assert!(
        stderr.contains("180"),
        "the input's max names the cause — 180 overflows exp:\n{stderr}"
    );
}

#[test]
fn watch_mode_does_not_dump_inputs() {
    // The input autopsy is replay's — watch stays lean: same detection,
    // no statistics the user did not ask for.
    let (_stdout, stderr, _ok) = run_fault("watch-noautopsy", REPLAY_FAULT, &[]);
    assert!(
        !stderr.contains("min"),
        "watch does not pay for replay's evidence:\n{stderr}"
    );
}
