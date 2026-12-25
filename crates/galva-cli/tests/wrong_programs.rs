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
// they execute (the checker's law: never a false positive on unknowns);
// `// expect-build E0xxx` pins a native-compilation refusal.
fn expected(source: &str, name: &str) -> (&'static str, String) {
    let line = source.lines().next().unwrap_or_default();
    if let Some(code) = line.strip_prefix("// expect-build ") {
        return ("build", code.trim().to_string());
    }
    if let Some(code) = line.strip_prefix("// expect-run ") {
        return ("run", code.trim().to_string());
    }
    let code = line
        .strip_prefix("// expect ")
        .map(str::trim)
        .filter(|code| code.starts_with('E'))
        .unwrap_or_else(|| {
            panic!("{name}: first line must be `// expect E0xxx`, `// expect-run E0xxx` or `// expect-build E0xxx`")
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

        let mut cmd = Command::new(cli);
        cmd.arg(command).arg(&path);
        let artifact = std::env::temp_dir().join(format!(
            "galva-wrong-build-{}-{}",
            std::process::id(),
            name.replace('.', "-")
        ));
        if command == "build" {
            cmd.arg("-o").arg(&artifact);
        }
        let out = cmd.current_dir(&root).output().expect("galva runs");
        let _ = std::fs::remove_file(&artifact);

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

/// Every diagnostic code production code can emit must have both halves of
/// its user-visible contract: one wrong program in this catalogue and one
/// section in each error-messages page. The scan keys on `with_code("E…")`,
/// not bare text, so constants and comments cannot masquerade as emissions.
#[test]
fn every_emitted_code_is_catalogued_and_documented() {
    let root = workspace_root();
    let mut emitted = std::collections::BTreeSet::new();
    for crate_dir in std::fs::read_dir(root.join("crates")).expect("crates reads") {
        let src = crate_dir.expect("crate entry").path().join("src");
        if !src.is_dir() {
            continue;
        }
        let mut stack = vec![src];
        while let Some(dir) = stack.pop() {
            for entry in std::fs::read_dir(dir).expect("src reads") {
                let path = entry.expect("src entry").path();
                if path.is_dir() {
                    stack.push(path);
                } else if path.extension().is_some_and(|e| e == "rs") {
                    let text = std::fs::read_to_string(path).expect("source reads");
                    let needle = "with_code(\"";
                    let mut rest = text.as_str();
                    while let Some(pos) = rest.find(needle) {
                        let after = &rest[pos + needle.len()..];
                        if after.len() >= 5
                            && after.starts_with('E')
                            && after[1..5].chars().all(|c| c.is_ascii_digit())
                        {
                            emitted.insert(after[..5].to_string());
                        }
                        rest = &after[1..];
                    }
                }
            }
        }
    }

    let mut catalogued = std::collections::BTreeSet::new();
    for entry in std::fs::read_dir(root.join("tests/wrong")).expect("wrong catalogue reads") {
        let path = entry.expect("wrong entry").path();
        if path.extension().is_some_and(|e| e == "gva") {
            let first = std::fs::read_to_string(path)
                .expect("wrong program reads")
                .lines()
                .next()
                .unwrap_or_default()
                .to_string();
            for prefix in ["// expect-build ", "// expect-run ", "// expect "] {
                if let Some(code) = first.strip_prefix(prefix) {
                    catalogued.insert(code.trim().to_string());
                }
            }
        }
    }

    let en =
        std::fs::read_to_string(root.join("website/src/content/docs/language/error-messages.md"))
            .expect("English error page reads");
    let fr = std::fs::read_to_string(
        root.join("website/src/content/docs/fr/language/error-messages.md"),
    )
    .expect("French error page reads");

    let mut missing = Vec::new();
    for code in emitted {
        if !catalogued.contains(&code) {
            missing.push(format!("{code}: no tests/wrong entry"));
        }
        let documented = |page: &str| {
            page.lines()
                .filter(|line| line.starts_with("## "))
                .flat_map(|line| {
                    line.split(|c: char| !(c == 'E' || c.is_ascii_digit()))
                        .filter(|part| {
                            part.len() == 5
                                && part.starts_with('E')
                                && part[1..].chars().all(|c| c.is_ascii_digit())
                        })
                        .map(str::to_string)
                        .collect::<Vec<_>>()
                })
                .collect::<std::collections::BTreeSet<_>>()
        };
        let en_codes = documented(&en);
        let fr_codes = documented(&fr);
        if !en_codes.contains(&code) {
            missing.push(format!("{code}: no English error-messages.md section"));
        }
        if !fr_codes.contains(&code) {
            missing.push(format!("{code}: no French error-messages.md section"));
        }
    }
    assert!(
        missing.is_empty(),
        "undocumented diagnostic codes:\n{}",
        missing.join("\n")
    );
}
