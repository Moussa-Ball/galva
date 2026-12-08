//! Layers in the reference interpreter: construction, `run`, member access,
//! nesting — the oracle semantics every backend will be measured against.

use galva_eval::Interpreter;
use galva_syntax::parser::parse_str;

fn run(program: &str) -> Result<Vec<String>, String> {
    let parsed = parse_str(program);
    assert!(
        !parsed.diagnostics.has_errors(),
        "the program must parse: {:?}",
        parsed
            .diagnostics
            .items
            .iter()
            .map(|d| d.headline())
            .collect::<Vec<_>>()
    );
    let mut interp = Interpreter::new();
    match interp.run(&parsed.program) {
        Ok(()) => Ok(interp.output.clone()),
        Err(e) => Err(e.message),
    }
}

#[test]
fn a_layer_constructs_and_runs() {
    let out = run(
        "layer Doubler(factor) {\n  scale = factor * 2\n  run(x) {\n    return x * scale\n  }\n}\nd = Doubler(3)\nprint(d(5))\n",
    )
    .expect("runs");
    assert_eq!(out, vec!["30"]);
}

#[test]
fn members_and_parameters_read_by_name_from_outside() {
    let out = run(
        "layer Doubler(factor) {\n  scale = factor * 2\n  run(x) {\n    return x * scale\n  }\n}\nd = Doubler(3)\nprint(d.scale)\nprint(d.factor)\n",
    )
    .expect("runs");
    assert_eq!(out, vec!["6", "3"]);
}

#[test]
fn constructor_arguments_bind_like_function_calls() {
    // Positional, then named, in any order — with defaults for the rest.
    let out = run(
        "layer Add(a, b = 10) {\n  total = a + b\n  run(x) {\n    return x + total\n  }\n}\nf = Add(1)\ng = Add(b: 2, a: 1)\nprint(f(0))\nprint(g(0))\n",
    )
    .expect("runs");
    assert_eq!(out, vec!["11", "3"]);
}

#[test]
fn members_evaluate_in_order_and_see_each_other() {
    let out = run(
        "layer L(n) {\n  a = n + 1\n  b = a * 2\n  run(x) {\n    return x + b\n  }\n}\nl = L(1)\nprint(l(0))\n",
    )
    .expect("runs");
    assert_eq!(out, vec!["4"]);
}

#[test]
fn layers_nest_and_compose() {
    let out = run(
        "layer Add(n) {\n  run(x) {\n    return x + n\n  }\n}\nlayer Twice(n) {\n  adder = Add(n)\n  run(x) {\n    return adder(adder(x))\n  }\n}\nt = Twice(3)\nprint(t(0))\nprint(t.adder)\n",
    )
    .expect("runs");
    assert_eq!(out[0], "6");
    assert_eq!(out[1], "<layer instance>");
}

#[test]
fn the_definition_environment_is_captured() {
    // Like a closure: member expressions read what was in scope where the
    // layer was written.
    let out = run(
        "base = 100\nlayer L() {\n  v = base + 1\n  run(x) {\n    return x + v\n  }\n}\nl = L()\nprint(l(0))\n",
    )
    .expect("runs");
    assert_eq!(out, vec!["101"]);
}

#[test]
fn calling_a_layer_without_run_is_a_clear_error() {
    let err =
        run("layer Bad(x) {\n  y = x + 1\n}\nb = Bad(1)\nprint(b(2))\n").expect_err("must fail");
    assert!(
        err.contains("no `run` block"),
        "the error says what is missing, got: {err}"
    );
}

#[test]
fn reading_an_unknown_member_is_a_clear_error() {
    let err =
        run("layer L() {\n  a = 1\n  run(x) {\n    return x\n  }\n}\nl = L()\nprint(l.nope)\n")
            .expect_err("must fail");
    assert!(
        err.contains("no member or parameter `nope`"),
        "the error names what is missing, got: {err}"
    );
}

#[test]
fn missing_constructor_argument_is_a_clear_error() {
    let err = run("layer L(a, b) {\n  run(x) {\n    return x\n  }\n}\nl = L(1)\n")
        .expect_err("must fail");
    assert!(
        err.contains("missing argument `b`"),
        "the error names the missing parameter, got: {err}"
    );
}

#[test]
fn a_layer_holding_tensors_runs_them() {
    let out = run(
        "layer Hold(seed) {\n  w = randn([a: 2], seed: seed)\n  run(x) {\n    return w * x\n  }\n}\nh = Hold(1)\nprint(h(2))\nprint(h.w)\n",
    )
    .expect("runs");
    assert_eq!(out.len(), 2);
    assert!(
        out[0].starts_with("tensor(a 2)"),
        "the run returns a tensor, got: {}",
        out[0]
    );
}
