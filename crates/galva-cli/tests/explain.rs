//! `galva explain` — the anatomy of a model (ADR 0018 §6): layer tree,
//! member shapes, per-member and total parameter counts. `train` is a
//! no-op in explain mode; construction runs, so the shapes are real.

use std::process::Command;

fn galva(args: &[&str], cwd: &std::path::Path) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_galva"))
        .args(args)
        .current_dir(cwd)
        .output()
        .expect("galva runs")
}

fn repo_root() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("the repository root exists")
}

#[test]
fn anatomy_of_nested_layers() {
    // train-xor.gva, hand-computed: XorNet is Hidden(2,8) then Linear(8,1).
    // Hidden wraps Linear(2,8): w [dimIn=2, dim=8] is 16, b [dim=8] is 8.
    // second: w [dimIn=8, dim=1] is 8, b [dim=1] is 1. Total 24 + 9 = 33.
    let out = galva(&["explain", "examples/train-xor.gva"], &repo_root());
    assert!(
        out.status.success(),
        "explain exits cleanly: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let expected = "\
m — XorNet — 33 parameters
├─ first — Hidden — 24
│  └─ lin — Linear — 24
│     ├─ w [dimIn=2, dim=8] — 16
│     └─ b [dim=8] — 8
└─ second — Linear — 9
   ├─ w [dimIn=8, dim=1] — 8
   └─ b [dim=1] — 1
";
    assert!(
        stdout.contains(expected),
        "the anatomy is exact\ngot:\n{stdout}"
    );
    // The anatomy is the whole output: the program's own prints are
    // silenced in explain mode, because execution is partial by design
    // (`train` is a no-op) — a "final loss" printed there would be the
    // loss of an untrained model, a lie the debugger must never tell.
    for noise in ["final loss", "predictions:"] {
        assert!(
            !stdout.contains(noise),
            "the program's print `{noise}` must not leak into the anatomy\ngot:\n{stdout}"
        );
    }
}

#[test]
fn train_is_a_no_op_in_explain_mode() {
    // The loss function errors the moment it is called. In explain mode
    // train never calls it — construction still runs, the anatomy prints.
    let dir = std::env::temp_dir().join("galva-explain-test");
    std::fs::create_dir_all(&dir).expect("temp dir");
    // The program needs the standard library — run it from the repo root
    // with a file inside the repo instead.
    let path = repo_root().join("target/explain-noop-test.gva");
    std::fs::write(
        &path,
        "use galva.nn\n\
         use galva.optim\n\
         dimIn = 2\n\
         dim = 2\n\
         layer Small(dimIn, dim) {\n\
         \x20 lin = Linear(dimIn, dim, seed: 1)\n\
         \x20 run(x) { return lin(x) }\n\
         }\n\
         m = Small(2, 2)\n\
         boom = (pred, tgt) => len(1)\n\
         data = {input: tensor([1, 2], axes: [dimIn]), target: tensor([1, 2], axes: [dim])}\n\
         train(m, data, epochs: 3, optimizer: AdamW(0.1), loss: boom)\n",
    )
    .expect("the test program writes");
    let out = galva(&["explain", "target/explain-noop-test.gva"], &repo_root());
    let _ = std::fs::remove_file(&path);
    assert!(
        out.status.success(),
        "train never ran the failing loss: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("m — Small — 6 parameters"),
        "the anatomy printed:\n{stdout}"
    );
}

#[test]
fn a_program_without_layers_says_so() {
    let out = galva(&["explain", "examples/hello.gva"], &repo_root());
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("no layers"),
        "the honest message:\n{stdout}"
    );
}
