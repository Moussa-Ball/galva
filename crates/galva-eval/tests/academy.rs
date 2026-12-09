//! The academy examples: every program the learning path dissects must run
//! in the reference interpreter and print exactly what the lessons quote.
//! The docs cite these files — a regression here means the site is lying
//! (AGENTS.md §8: every code sample on the site is a real, tested file).

use galva_eval::Interpreter;
use galva_syntax::parser::parse_str;

fn run_file(path: &str) -> Vec<String> {
    let source = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path} reads: {e}"));
    let parsed = parse_str(&source);
    assert!(
        !parsed.diagnostics.has_errors(),
        "{path} parses: {:?}",
        parsed
            .diagnostics
            .items
            .iter()
            .map(|d| d.headline())
            .collect::<Vec<_>>()
    );
    let mut interp = Interpreter::new();
    match interp.run(&parsed.program) {
        Ok(()) => interp.output,
        Err(err) => panic!("{path} runs: {}", err.message),
    }
}

fn academy(name: &str) -> String {
    format!(
        "{}/../../examples/academy/{name}",
        env!("CARGO_MANIFEST_DIR")
    )
}

#[test]
fn first_spark() {
    let out = run_file(&academy("00-first-spark.gva"));
    assert_eq!(
        out,
        ["The spark is lit.", "5", "40", "3.5", "Galva is awake"]
    );
}

#[test]
fn labeled_boxes() {
    let out = run_file(&academy("01-labeled-boxes.gva"));
    assert_eq!(
        out,
        ["9", "12", "36", "4 batteries of 9 volts give 36 volts"]
    );
}

#[test]
fn tireless_loop() {
    let out = run_file(&academy("02-tireless-loop.gva"));
    assert!(out.len() == 10, "5 iterations + sum + 4 measurements");
    assert_eq!(out[0], "iteration 0");
    assert_eq!(out[5], "1 + 2 + ... + 100 = 5050");
    assert_eq!(out[6], "measured 4");
}

#[test]
fn build_a_machine() {
    let out = run_file(&academy("03-build-a-machine.gva"));
    assert_eq!(out, ["21", "300", "5", "81"]);
}

#[test]
fn decisions() {
    let out = run_file(&academy("04-decisions.gva"));
    assert_eq!(out[0], "fever");
    assert_eq!(out[1], "light rain jacket");
    assert_eq!(out[2], "1");
    assert!(out.contains(&"fizzbuzz".to_string()));
}

#[test]
fn first_grid() {
    let out = run_file(&academy("10-first-grid.gva"));
    assert!(out[0].starts_with("tensor(rows 2 × cols 3)"));
    assert!(out[1].contains("11.000"));
}

#[test]
fn axes_are_names() {
    let out = run_file(&academy("11-axes-are-names.gva"));
    assert_eq!(out[0], "tensor(cols 3) [2.500, 3.500, 4.500]");
    assert_eq!(out[1], "tensor(rows 2) [2.000, 5.000]");
    assert_eq!(out[2], "rows 2 × cols 3");
}

#[test]
fn the_dot() {
    let out = run_file(&academy("12-the-dot.gva"));
    assert_eq!(out[0], "tensor(batch 1 × dim 2) [3.000, 1.000]");
}

#[test]
fn one_dial_learns() {
    let out = run_file(&academy("20-one-dial.gva"));
    // The machine must find w = 2 — the whole point of the lesson.
    let last = out
        .iter()
        .find(|l| l.starts_with("final w:"))
        .expect("final w line");
    let w: f64 = last
        .trim_start_matches("final w: ")
        .parse()
        .expect("w parses");
    assert!((w - 2.0).abs() < 1e-4, "the dial converges to 2, got {w}");
    assert!(out.iter().any(|l| l.contains("the machine found it alone")));
}

#[test]
fn xor_first_network() {
    let out = run_file(&academy("21-xor-first-network.gva"));
    let loss = |line_prefix: &str| -> f64 {
        out.iter()
            .find(|l| l.starts_with(line_prefix))
            .unwrap_or_else(|| panic!("line `{line_prefix}` exists"))
            .rsplit(':')
            .next()
            .expect("colon")
            .trim()
            .parse()
            .expect("number")
    };
    let before = loss("loss at start");
    let after = loss("loss at end");
    assert!(
        after < before / 100.0,
        "the committee learns: loss {before} -> {after}"
    );
}
