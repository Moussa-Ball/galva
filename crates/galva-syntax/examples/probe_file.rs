//! Parse one file — for fuzz minimization under memory caps.

use galva_syntax::parser::parse_str;

fn main() {
    let path = std::env::args().nth(1).expect("usage: probe_file <path>");
    let source = std::fs::read_to_string(&path).expect("read input");
    let parsed = parse_str(&source);
    println!("parsed, diagnostics: {}", parsed.diagnostics.items.len());
}
