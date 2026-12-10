//! Wrong-program catalogue: every `.gva` file under `tests/wrong/` must be
//! rejected by `galva check` with exactly the diagnostic code its `// expect`
//! header declares. This is the user-visible half of M2's exit criterion —
//! the diagnostics a real user meets, pinned end to end through the CLI
//! (ROADMAP.md M2, AGENTS.md §6).

use std::process::Command;

fn workspace_root() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|crates| crates.parent())
        .expect("the crate lives in <workspace>/crates/galva-cli")
        .to_path_buf()
}

// `// expect E0xxx` pins a `galva check` diagnostic; `// expect-run E0xxx`
// pins a `galva run` diagnostic for wrong programs that only fail once
// they execute (the checker's law: never a false positive on unknowns).
fn expected(source: &str, name: &str) -> (&'static str, String) {
    let line = source.lines().next().unwrap_or_default();
    if let Some(code) = line.strip_prefix("// expect-run ") {
        return ("run", code.trim().to_string());
    }
    let code = line
        .strip_prefix("// expect ")
        .map(str::trim)
        .filter(|code| code.starts_with('E'))
        .unwrap_or_else(|| {
            panic!("{name}: first line must be `// expect E0xxx` or `// expect-run E0xxx`")
        });
    ("check", code.to_string())
}

#[test]
fn every_wrong_program_fails_with_its_declared_code() {
    let root = workspace_root();
    let dir = root.join("tests").join("wrong");
    let cli = env!("CARGO_BIN_EXE_galva");

    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .expect("tests/wrong exists")
        .map(|e| e.expect("readable entry").path())
        .filter(|p| p.extension().is_some_and(|ext| ext == "gva"))
        .collect();
    files.sort();
    assert!(!files.is_empty(), "the catalogue must not be empty");

    for path in files {
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        let source = std::fs::read_to_string(&path).expect("wrong program reads");
        let (command, want) = expected(&source, &name);

        let out = Command::new(cli)
            .arg(command)
            .arg(&path)
            .current_dir(&root)
            .output()
            .expect("galva runs");

        assert!(
            !out.status.success(),
            "{name}: the checker must refuse the program"
        );

        let rendered = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            rendered.contains(&want),
            "{name}: expected diagnostic {want}, got:\n{rendered}"
        );

        // Exactly one error family per catalogue entry: a second, unrelated
        // diagnostic would mean the test pins noise, not behavior.
        let other: Vec<_> = rendered
            .split("error[")
            .skip(1)
            .map(|chunk| &chunk[..5])
            .filter(|code| *code != want)
            .collect();
        assert!(
            other.is_empty(),
            "{name}: unexpected extra diagnostics {other:?} in:\n{rendered}"
        );
    }
}
