//! Standard library resolution must not depend on the program living inside
//! the galva source tree. A user writes their first model anywhere — their
//! home, a scratch directory — and `use galva` has to resolve because the
//! standard library ships next to the executable, not because an ancestor
//! directory happens to be the repository clone. Regression test for the
//! E0115 first-contact wall (SPEC §15, ADR 0019).

use std::process::Command;

fn write_temp_program(name: &str, source: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("galva-stdres-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let file = dir.join(name);
    std::fs::write(&file, source).expect("program written");
    file
}

#[test]
fn prelude_resolves_outside_the_repository_tree() {
    let file = write_temp_program("first-model.gva", "use galva\nprint(\"ok\")\n");
    // No ancestor of the temp directory contains a std/ — if resolution finds
    // one, it can only be through the executable, never through the walk-up.
    let out = Command::new(env!("CARGO_BIN_EXE_galva"))
        .arg("check")
        .arg(&file)
        .output()
        .expect("the cli runs");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !stderr.contains("E0115"),
        "use galva must resolve outside the repository tree, got:\n{stderr}"
    );
    assert!(out.status.success(), "check passes, got:\n{stderr}");
}

#[test]
fn module_resolves_outside_the_repository_tree() {
    let file = write_temp_program("uses-nn.gva", "use galva.nn\nprint(\"ok\")\n");
    let out = Command::new(env!("CARGO_BIN_EXE_galva"))
        .arg("check")
        .arg(&file)
        .output()
        .expect("the cli runs");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !stderr.contains("E0115") && !stderr.contains("no module"),
        "use galva.nn must resolve outside the repository tree, got:\n{stderr}"
    );
    assert!(out.status.success(), "check passes, got:\n{stderr}");
}

#[test]
fn galva_std_env_overrides_the_search() {
    // An explicit GALVA_STD pointing at a directory without the module must
    // produce the module-missing error — proof the variable is consulted.
    let file = write_temp_program("env-override.gva", "use galva.nn\nprint(\"ok\")\n");
    let empty = std::env::temp_dir().join(format!("galva-stdres-empty-{}", std::process::id()));
    std::fs::create_dir_all(&empty).expect("empty dir");
    let out = Command::new(env!("CARGO_BIN_EXE_galva"))
        .arg("check")
        .arg(&file)
        .env("GALVA_STD", &empty)
        .output()
        .expect("the cli runs");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("no module")
            || stderr.contains("E0115")
            || stderr.contains("no standard library"),
        "GALVA_STD must override resolution — the empty dir has no nn.gva, got:\n{stderr}"
    );
}
