//! Module semantics in the native compiler: the same rules the reference
//! interpreter enforces, with the same plain-words errors — and never a crash.

/// A circular import is an error in plain words, never a stack overflow
/// (AGENTS.md: a compiler crash on any input is a bug).
#[test]
fn circular_imports_error_instead_of_crashing() {
    let dir = std::env::temp_dir().join(format!("galva-circ-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("a.gva"), "use \"./b.gva\"\nprint(\"a\")\n").unwrap();
    std::fs::write(dir.join("b.gva"), "use \"./a.gva\"\nprint(\"b\")\n").unwrap();

    let source = std::fs::read_to_string(dir.join("a.gva")).unwrap();
    let parsed = galva_syntax::parser::parse_str(&source);
    assert!(!parsed.diagnostics.has_errors());
    let object = dir.join("out.o");
    let result = galva_codegen_llvm::compile_to_object_in(&parsed.program, &object, &dir);

    let _ = std::fs::remove_dir_all(&dir);
    let err = result.expect_err("circular imports are an error, not a crash");
    assert!(
        err.0.contains("circular import"),
        "the error names the cycle in plain words: {err}"
    );
}
