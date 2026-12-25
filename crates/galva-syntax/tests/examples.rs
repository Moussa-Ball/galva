//! Every example in `examples/` and every planned example in
//! `examples-planned/` must parse without a single diagnostic. These files
//! are the living proof of the specification — today's grammar already knows
//! tomorrow's syntax well enough to read it.

use std::fs;
use std::path::Path;

use galva_syntax::parser::parse_str;

fn examples_dir() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples")
}

#[test]
fn all_examples_parse_cleanly() {
    let mut files = Vec::new();
    for dir in [
        examples_dir(),
        examples_dir().with_file_name("examples-planned"),
    ] {
        let dir_files: Vec<_> = fs::read_dir(&dir)
            .expect("examples directory exists")
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().is_some_and(|ext| ext == "gva"))
            .collect();
        files.extend(dir_files);
    }
    files.sort_by_key(|e| e.path());
    assert!(!files.is_empty(), "no examples found");

    let mut failures = Vec::new();
    for entry in &files {
        let path = entry.path();
        let source = fs::read_to_string(&path).expect("readable example");
        let parsed = parse_str(&source);
        if !parsed.diagnostics.is_empty() {
            let rendered = parsed
                .diagnostics
                .items
                .iter()
                .map(|d| d.headline())
                .collect::<Vec<_>>()
                .join("\n  ");
            failures.push(format!("{}:\n  {rendered}", path.display()));
        }
    }
    assert!(
        failures.is_empty(),
        "examples failed to parse:\n\n{}",
        failures.join("\n\n")
    );
}

#[test]
fn spec_readme_examples_parse() {
    // The README and SPEC hold the project's promises: their Galva blocks must parse.
    for doc in ["../../README.md", "../../SPEC.md"] {
        let path = examples_dir().join(doc);
        let Ok(markdown) = fs::read_to_string(&path) else {
            continue;
        };
        let mut block = String::new();
        let mut in_block = false;
        let mut blocks = Vec::new();
        for line in markdown.lines() {
            if line.starts_with("```galva") {
                in_block = true;
                block.clear();
            } else if in_block && line.starts_with("```") {
                in_block = false;
                blocks.push(std::mem::take(&mut block));
            } else if in_block {
                block.push_str(line);
                block.push('\n');
            }
        }
        for (i, source) in blocks.iter().enumerate() {
            let parsed = parse_str(source);
            assert!(
                parsed.diagnostics.is_empty(),
                "{doc} galva block #{i} fails to parse:\n{}\ndiagnostics: {:?}",
                source,
                parsed
                    .diagnostics
                    .items
                    .iter()
                    .map(|d| d.headline())
                    .collect::<Vec<_>>()
            );
        }
    }
}
