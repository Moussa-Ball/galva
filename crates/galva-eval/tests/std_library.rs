//! The standard library proof: the same XOR training, written with
//! galva.nn and galva.optim — the library is real Galva, used for real.

use galva_eval::Interpreter;
use galva_syntax::parser::parse_str;

fn loss_of(line: &str) -> f32 {
    line.rsplit(':')
        .next()
        .expect("loss line has a colon")
        .trim()
        .parse()
        .expect("loss parses as a number")
}

#[test]
fn the_std_library_example_trains_xor() {
    // Runs the real file — module resolution, the library and training all
    // exercise each other. Before `adam` detached its outputs, 2000 steps
    // chained the autodiff graph through every step and this took minutes;
    // detached, it takes seconds — a regression here would time out.
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/mlp-std.gva")
        .canonicalize()
        .expect("the example exists");
    let source = std::fs::read_to_string(&path).expect("the example reads");
    let parsed = parse_str(&source);
    assert!(
        !parsed.diagnostics.has_errors(),
        "the example must parse: {:?}",
        parsed
            .diagnostics
            .items
            .iter()
            .map(|d| d.headline())
            .collect::<Vec<_>>()
    );
    let mut interp = Interpreter::new();
    interp
        .run_file(&parsed.program, &path)
        .unwrap_or_else(|e| panic!("the example must run to the end: {}", e.message));

    let before = interp
        .output
        .iter()
        .find(|l| l.starts_with("loss at start"))
        .map(|l| loss_of(l))
        .expect("the program prints the starting loss");
    let after = interp
        .output
        .iter()
        .find(|l| l.starts_with("loss at end"))
        .map(|l| loss_of(l))
        .expect("the program prints the final loss");

    assert!(
        after < before * 0.1,
        "training must cut the loss by at least 10x (was {before} -> {after})"
    );
    assert!(
        after < 0.05,
        "XOR should be essentially solved, loss is {after}"
    );
}

#[test]
fn the_std_library_recovers_a_linear_law() {
    // The regression proof: y = 2x + 1 is recovered exactly. This exercises
    // mseLoss — and through it the backward rule of multi-axis reductions,
    // which nothing else covers end to end.
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/learn-linear.gva")
        .canonicalize()
        .expect("the example exists");
    let source = std::fs::read_to_string(&path).expect("the example reads");
    let parsed = parse_str(&source);
    assert!(!parsed.diagnostics.has_errors());
    let mut interp = Interpreter::new();
    interp
        .run_file(&parsed.program, &path)
        .unwrap_or_else(|e| panic!("the example must run to the end: {}", e.message));

    let line = interp
        .output
        .iter()
        .find(|l| l.starts_with("w:"))
        .expect("the program prints the learned parameters");
    // `w: 2  b: 1.0000001192092896` — the law is recovered, not approximated.
    assert!(
        line.contains("w: 2"),
        "the slope must be exactly 2 (got: {line})"
    );
}
