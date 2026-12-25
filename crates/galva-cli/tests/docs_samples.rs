//! Docs-sample verification (AGENTS.md §8): every Galva code block in the
//! website documentation is mechanicaly checked, never trusted to be current.
//!
//! Classification, by an HTML comment immediately above the fence:
//!   (none)                    — a complete program: `galva check` must pass
//!   <!-- galva: fragment -->  — an illustrative partial, not checkable alone
//!   <!-- galva: planned -->   — shows planned syntax: must NOT check today,
//!                               so the test forces reclassification the day
//!                               the feature lands
//!   <!-- galva: error EXXXX --> — intentionally wrong: `galva check` must
//!                               fail with exactly that diagnostic code
//!
//! English and French pages must carry the same blocks with the same
//! classifications — the parity rule of §8 applies to the harness inputs too.

use std::process::Command;

fn workspace_root() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|crates| crates.parent())
        .expect("the crate lives in <workspace>/crates/galva-cli")
        .to_path_buf()
}

#[derive(Debug, PartialEq, Clone)]
enum Kind {
    Complete,
    Fragment,
    Planned,
    Error(String),
    RunError(String),
    BuildError(String),
}

#[derive(Debug)]
struct Sample {
    file: String,
    index: usize,
    kind: Kind,
    code: String,
}

fn extract(root: &std::path::Path) -> Vec<Sample> {
    let docs = root.join("website/src/content/docs");
    let mut out = Vec::new();
    let mut stack = vec![docs];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).expect("docs dir reads") {
            let path = entry.expect("entry").path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|e| e == "md" || e == "mdx") {
                let text = std::fs::read_to_string(&path).expect("page reads");
                let rel = path
                    .strip_prefix(root)
                    .unwrap()
                    .to_string_lossy()
                    .to_string();
                scan_page(&rel, &text, &mut out);
            }
        }
    }
    out
}

fn scan_page(file: &str, text: &str, out: &mut Vec<Sample>) {
    let mut rest = text;
    let mut index = 0;
    while let Some(open) = rest.find("```") {
        let after_open = &rest[open + 3..];
        let Some(eol) = after_open.find('\n') else {
            break;
        };
        let lang = after_open[..eol].trim();
        let body_start = open + 3 + eol + 1;
        let Some(close) = rest[body_start..].find("```") else {
            break;
        };
        let body = &rest[body_start..body_start + close];

        if lang == "galva" || lang == "gva" {
            // the marker, if any, sits on the lines just above the fence
            let before = &rest[..open];
            let kind = classify(before);
            out.push(Sample {
                file: file.to_string(),
                index,
                kind,
                code: body.trim().to_string(),
            });
            index += 1;
        }
        rest = &rest[body_start + close + 3..];
    }
}

fn classify(before: &str) -> Kind {
    // look at the trailing non-empty lines above the fence for a marker
    let tail: Vec<&str> = before
        .lines()
        .rev()
        .take(4)
        .filter(|l| !l.trim().is_empty())
        .collect();
    for line in tail {
        let line = line.trim();
        if let Some(inner) = line
            .strip_prefix("<!-- galva:")
            .and_then(|l| l.strip_suffix("-->"))
        {
            let inner = inner.trim();
            if inner == "fragment" {
                return Kind::Fragment;
            }
            if inner == "planned" {
                return Kind::Planned;
            }
            if let Some(code) = inner.strip_prefix("build-error ") {
                return Kind::BuildError(code.trim().to_string());
            }
            if let Some(code) = inner.strip_prefix("run-error ") {
                return Kind::RunError(code.trim().to_string());
            }
            if let Some(code) = inner.strip_prefix("error ") {
                return Kind::Error(code.trim().to_string());
            }
            panic!("unknown galva sample marker: {inner}");
        }
    }
    Kind::Complete
}

fn galva_check(root: &std::path::Path, cli: &str, code: &str) -> String {
    galva_cmd(root, cli, "check", code)
}

fn galva_cmd(root: &std::path::Path, cli: &str, cmd: &str, code: &str) -> String {
    let probe = root.join(".docs-sample-probe.gva");
    std::fs::write(&probe, format!("{code}\n")).expect("probe writes");
    let out = Command::new(cli)
        .arg(cmd)
        .arg(&probe)
        .current_dir(root)
        .output()
        .expect("galva runs");
    let _ = std::fs::remove_file(&probe);
    format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

fn galva_build(root: &std::path::Path, cli: &str, code: &str) -> String {
    let probe = root.join(".docs-sample-probe.gva");
    std::fs::write(&probe, format!("{code}\n")).expect("probe writes");
    let artifact =
        std::env::temp_dir().join(format!("galva-docs-sample-build-{}", std::process::id()));
    let out = Command::new(cli)
        .arg("build")
        .arg(&probe)
        .arg("-o")
        .arg(&artifact)
        .current_dir(root)
        .output()
        .expect("galva runs");
    let _ = std::fs::remove_file(&probe);
    let _ = std::fs::remove_file(&artifact);
    format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

#[test]
fn docs_samples_match_their_classification() {
    let root = workspace_root();
    let cli = env!("CARGO_BIN_EXE_galva");
    let samples = extract(&root);
    assert!(!samples.is_empty(), "the harness must find docs samples");

    let mut problems = Vec::new();
    for sample in &samples {
        let label = format!("{}#{}", sample.file, sample.index);
        match &sample.kind {
            Kind::Fragment => {
                // a fragment may reference names it does not define — that is
                // what makes it a fragment — but its syntax must be real:
                // syntax errors (E000x, E001x) are never acceptable.
                let out = galva_check(&root, cli, &sample.code);
                let syntax = [
                    "E0001", "E0002", "E0003", "E0004", "E0010", "E0011", "E0012",
                ];
                if let Some(code) = syntax.iter().find(|c| out.contains(*c)) {
                    problems.push(format!("{label}: fragment with broken syntax ({code}) — fragments may be partial, never ungrammatical"));
                }
            }
            Kind::Complete => {
                let out = galva_check(&root, cli, &sample.code);
                if !out.contains("no problems found") {
                    let first = out.lines().next().unwrap_or("").to_string();
                    problems.push(format!(
                        "{label}: expected a clean check — {first}\n\
                         (if this is an illustrative partial, mark it `<!-- galva: fragment -->`;\n\
                          if it shows planned syntax, mark it `<!-- galva: planned -->`;\n\
                          otherwise fix the sample — EN and FR in the same change)"
                    ));
                }
            }
            Kind::Planned => {
                let out = galva_check(&root, cli, &sample.code);
                if out.contains("no problems found") {
                    problems.push(format!(
                        "{label}: marked planned but checks clean today — the feature landed:\n\
                         remove the marker so the sample is verified as complete"
                    ));
                }
            }
            Kind::Error(want) => {
                let out = galva_check(&root, cli, &sample.code);
                if out.contains("no problems found") {
                    problems.push(format!(
                        "{label}: expected error {want}, but the sample checks clean"
                    ));
                } else if !out.contains(want) {
                    let first = out.lines().next().unwrap_or("").to_string();
                    problems.push(format!("{label}: expected {want}, got — {first}"));
                }
            }
            Kind::RunError(want) => {
                let out = galva_cmd(&root, cli, "run", &sample.code);
                if !out.contains(want) {
                    let first = out.lines().next().unwrap_or("").to_string();
                    problems.push(format!("{label}: expected run-time {want}, got — {first}"));
                }
            }
            Kind::BuildError(want) => {
                // The sample itself is valid Galva — checking or running it is
                // fine — but native compilation must refuse with the pinned code.
                let checked = galva_check(&root, cli, &sample.code);
                if !checked.contains("no problems found") {
                    let first = checked.lines().next().unwrap_or("").to_string();
                    problems.push(format!(
                        "{label}: a build-error sample must be valid Galva first — {first}"
                    ));
                }
                let out = galva_build(&root, cli, &sample.code);
                if out.contains("no problems found") || !out.contains(want) {
                    let first = out.lines().next().unwrap_or("").to_string();
                    problems.push(format!(
                        "{label}: expected build-time {want}, got — {first}"
                    ));
                }
            }
        }
    }

    // EN/FR parity: same relative path below the locale root, same count of
    // galva blocks per page, same classification sequence.
    let mut en: std::collections::BTreeMap<String, Vec<&Kind>> = Default::default();
    let mut fr: std::collections::BTreeMap<String, Vec<&Kind>> = Default::default();
    for s in &samples {
        if let Some(rel) = s.file.strip_prefix("website/src/content/docs/fr/") {
            fr.entry(rel.to_string()).or_default().push(&s.kind);
        } else if let Some(rel) = s.file.strip_prefix("website/src/content/docs/") {
            en.entry(rel.to_string()).or_default().push(&s.kind);
        }
    }
    for (page, kinds) in &en {
        match fr.get(page) {
            None => problems.push(format!("{page}: exists in English but not in French")),
            Some(frk) if frk.len() != kinds.len() => problems.push(format!(
                "{page}: {} galva blocks in English but {} in French",
                kinds.len(),
                frk.len()
            )),
            Some(frk) if frk != kinds => problems.push(format!(
                "{page}: sample classifications differ between English and French"
            )),
            _ => {}
        }
    }
    for page in fr.keys() {
        if !en.contains_key(page) {
            problems.push(format!("{page}: exists in French but not in English"));
        }
    }

    assert!(
        problems.is_empty(),
        "docs samples problems:\n\n{}",
        problems.join("\n\n")
    );
}
