//! Modules end to end: use, export, privacy, cycles — SPEC §15.

use galva_eval::Interpreter;
use galva_syntax::parser::parse_str;

fn write(dir: &std::path::Path, name: &str, source: &str) {
    std::fs::write(dir.join(name), source).unwrap();
}

fn run_file(path: &std::path::Path) -> Result<Vec<String>, String> {
    let source = std::fs::read_to_string(path).unwrap();
    let parsed = parse_str(&source);
    assert!(!parsed.diagnostics.has_errors());
    let mut interp = Interpreter::new();
    interp
        .run_file(&parsed.program, path)
        .map_err(|e| e.message)?;
    Ok(interp.output)
}

#[test]
fn exported_names_are_visible_private_ones_are_not() {
    let dir = std::env::temp_dir().join("galva-mod-test-1");
    std::fs::create_dir_all(&dir).unwrap();
    write(
        &dir,
        "blocks.gva",
        "fn square(x) {\n  return x * x\n}\nexport fn hyp2(a, b) {\n  return square(a) + square(b)\n}\nsecret = 42\n",
    );
    write(
        &dir,
        "main.gva",
        "use \"./blocks.gva\"\nprint(\"{hyp2(3, 4)}\")\n",
    );
    let out = run_file(&dir.join("main.gva")).expect("runs");
    assert_eq!(out, vec!["25".to_string()]);
}

#[test]
fn private_names_do_not_leak() {
    let dir = std::env::temp_dir().join("galva-mod-test-2");
    std::fs::create_dir_all(&dir).unwrap();
    write(
        &dir,
        "blocks.gva",
        "secret = 42\nexport fn noop() { return 0 }\n",
    );
    write(&dir, "main.gva", "use \"./blocks.gva\"\nx = secret\n");
    let err = run_file(&dir.join("main.gva")).expect_err("must fail");
    assert!(err.contains("secret"), "got: {err}");
}

#[test]
fn circular_imports_are_an_error_in_plain_words() {
    let dir = std::env::temp_dir().join("galva-mod-test-3");
    std::fs::create_dir_all(&dir).unwrap();
    write(
        &dir,
        "a.gva",
        "use \"./b.gva\"\nexport fn aFn() { return 1 }\n",
    );
    write(
        &dir,
        "b.gva",
        "use \"./a.gva\"\nexport fn bFn() { return 2 }\n",
    );
    let err = run_file(&dir.join("a.gva")).expect_err("must fail");
    assert!(err.contains("circular import"), "got: {err}");
}

#[test]
fn modules_evaluate_once() {
    let dir = std::env::temp_dir().join("galva-mod-test-4");
    std::fs::create_dir_all(&dir).unwrap();
    write(
        &dir,
        "once.gva",
        "print(\"module evaluated\")\nexport fn f() { return 1 }\n",
    );
    write(
        &dir,
        "main.gva",
        "use \"./once.gva\"\nuse \"./once.gva\"\nprint(\"{f()}\")\n",
    );
    let out = run_file(&dir.join("main.gva")).expect("runs");
    assert_eq!(
        out.iter().filter(|l| *l == "module evaluated").count(),
        1,
        "the module body runs exactly once: {out:?}"
    );
}
