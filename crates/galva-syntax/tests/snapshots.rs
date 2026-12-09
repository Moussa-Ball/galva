//! Snapshot tests for parser AST output and syntax error rendering (M1).

use galva_diagnostics::{ColorChoice, render};
use galva_syntax::parser::parse_str;

fn render_errors(source: &str) -> String {
    let parsed = parse_str(source);
    parsed
        .diagnostics
        .items
        .iter()
        .map(|d| render(d, source, "example.gva", ColorChoice::Never).text)
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn ast_snapshot_function_and_layer() {
    let source = "\
fn norm(x: [tokens, dim] f32, eps: f32 = 1e-5) -> [tokens, dim] f32 {
  return x / sqrt(mean(x * x, over: dim) + eps)
}

layer Block(dim) {
  w = weights([dim, hidden: dim * 2])

  run(x) {
    return x -> norm
  }
}
";
    let parsed = parse_str(source);
    assert!(parsed.diagnostics.is_empty(), "expected clean parse");
    insta::assert_debug_snapshot!(parsed.program);
}

#[test]
fn syntax_error_snapshot_semicolon() {
    insta::assert_snapshot!(render_errors("x = 1;\n"));
}

#[test]
fn syntax_error_snapshot_c_operators_and_recovery() {
    let source = "ok = !flag && ready\nx = \ny = 2\n";
    insta::assert_snapshot!(render_errors(source));
}

#[test]
fn syntax_error_snapshot_unclosed_text_and_comment() {
    let source = "s = \"hello\n/* still open";
    insta::assert_snapshot!(render_errors(source));
}
