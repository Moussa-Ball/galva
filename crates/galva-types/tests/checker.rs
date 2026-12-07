//! The checker contract: real errors are caught before running, valid programs
//! pass in silence. Every example that runs today must check clean.

use galva_types::check_source;

fn messages(source: &str) -> Vec<String> {
    check_source(source)
        .items
        .iter()
        .map(|d| d.headline())
        .collect()
}

#[test]
fn undefined_name_is_caught_with_a_suggestion() {
    let msgs = messages("result = vlaues + 1\n");
    assert_eq!(msgs.len(), 1, "exactly one error: {msgs:?}");
    assert!(
        msgs[0].contains("there is no `vlaues` in scope"),
        "got: {}",
        msgs[0]
    );
}

#[test]
fn defined_names_pass() {
    let msgs = messages("values = 1\nresult = values + 1\nprint(result)\n");
    assert!(msgs.is_empty(), "no errors expected: {msgs:?}");
}

#[test]
fn duplicate_axis_names_are_rejected_statically() {
    let msgs = messages("dim = 8\nw = randn([dim, dim])\n");
    assert_eq!(msgs.len(), 1, "exactly one error: {msgs:?}");
    assert!(msgs[0].contains("two axes named `dim`"), "got: {}", msgs[0]);
}

#[test]
fn broadcast_size_mismatch_is_caught() {
    let msgs = messages("x = randn([dim: 3]) + randn([dim: 4])\n");
    assert_eq!(msgs.len(), 1, "exactly one error: {msgs:?}");
    assert!(
        msgs[0].contains("axis `dim` is 3 on one side and 4 on the other"),
        "got: {}",
        msgs[0]
    );
}

#[test]
fn compatible_broadcast_passes() {
    let msgs = messages("x = randn([dim: 3]) + randn([dim: 3])\n");
    assert!(msgs.is_empty(), "no errors expected: {msgs:?}");
}

#[test]
fn contraction_over_a_missing_axis_is_caught() {
    let msgs = messages(
        "w = randn([dimIn: 3, dim: 4])\ny = randn([dimIn: 3, dim: 4])\nz = w.dot(y, over: [batch])\n",
    );
    assert_eq!(msgs.len(), 1, "exactly one error: {msgs:?}");
    assert!(
        msgs[0].contains("cannot contract over `batch`"),
        "got: {}",
        msgs[0]
    );
}

#[test]
fn contraction_size_mismatch_is_caught() {
    let msgs = messages(
        "w = randn([dimIn: 3, dim: 4])\nx = randn([tokens: 2, dimIn: 5])\ny = x.dot(w, over: [dimIn])\n",
    );
    assert_eq!(msgs.len(), 1, "exactly one error: {msgs:?}");
    assert!(
        msgs[0].contains("axis `dimIn` is 5 on one side and 3 on the other"),
        "got: {}",
        msgs[0]
    );
}

#[test]
fn sound_contraction_passes() {
    let msgs = messages(
        "w = randn([dimIn: 3, dim: 4])\nx = randn([tokens: 2, dimIn: 3])\ny = x.dot(w, over: [dimIn])\n",
    );
    assert!(msgs.is_empty(), "no errors expected: {msgs:?}");
}

#[test]
fn functions_resolve_recursively_and_locally() {
    let msgs = messages(
        "fn forward(x) {\n  return activations(x)\n}\nfn activations(x) {\n  return x\n}\ny = forward(1)\n",
    );
    assert!(msgs.is_empty(), "mutual references resolve: {msgs:?}");
}

#[test]
fn unknown_shapes_stay_silent() {
    // tensor() shapes are not tracked — no guesswork, no false positive.
    let msgs = messages("x = tensor([1, 2], axes: [tokens: 2])\ny = x.dot(x, over: [tokens])\n");
    assert!(msgs.is_empty(), "silence when shapes are unknown: {msgs:?}");
}

// ---- the examples that run today must all check clean ----

#[test]
fn runnable_examples_check_clean() {
    for file in [
        "../../examples/fibonacci.gva",
        "../../examples/fizzbuzz.gva",
        "../../examples/learn-xor.gva",
        "../../examples/learn-mnist.gva",
        "../../examples/tiny-gpt.gva",
        "../../examples/kernel-norm.gva",
        "../../examples/mlp-std.gva",
        "../../examples/learn-linear.gva",
        "../../std/nn.gva",
        "../../std/optim.gva",
    ] {
        // File-based checking, like the CLI: `use` resolves against real paths.
        let source = std::fs::read_to_string(file).expect("example exists");
        let parsed = galva_syntax::parser::parse_str(&source);
        assert!(
            !parsed.diagnostics.has_errors(),
            "{file} must parse: {:?}",
            parsed
                .diagnostics
                .items
                .iter()
                .map(|d| d.headline())
                .collect::<Vec<_>>()
        );
        let mut checker = galva_types::Checker::new();
        checker.base_dir = std::path::Path::new(file).parent().map(|p| p.to_path_buf());
        checker.check_program(&parsed.program);
        let msgs: Vec<String> = checker
            .diagnostics
            .items
            .iter()
            .map(|d| d.headline())
            .collect();
        assert!(msgs.is_empty(), "{file} must check clean: {msgs:?}");
    }
}

// ---- inference through user functions ----

#[test]
fn shape_errors_inside_functions_surface_at_the_call() {
    // The mismatch lives inside `forward`, but the shapes come from the call.
    let msgs = messages(
        "fn forward(x, w) {\n  return x.dot(w, over: [dimIn])\n}\nx = randn([tokens: 2, dimIn: 5])\nw = randn([dimIn: 3, dim: 4])\ny = forward(x, w)\n",
    );
    assert_eq!(msgs.len(), 1, "exactly one error: {msgs:?}");
    assert!(
        msgs[0].contains("axis `dimIn` is 5 on one side and 3 on the other"),
        "got: {}",
        msgs[0]
    );
}

#[test]
fn sound_shapes_flow_through_functions() {
    let msgs = messages(
        "fn forward(x, w) {\n  return x.dot(w, over: [dimIn])\n}\nx = randn([tokens: 2, dimIn: 3])\nw = randn([dimIn: 3, dim: 4])\ny = forward(x, w)\n",
    );
    assert!(msgs.is_empty(), "no errors expected: {msgs:?}");
}

#[test]
fn errors_compose_through_nested_calls() {
    let msgs = messages(
        "fn layer(x, w) {\n  return x.dot(w, over: [dimIn])\n}\nfn forward(x, w) {\n  return layer(x, w)\n}\nx = randn([tokens: 2, dimIn: 9])\nw = randn([dimIn: 3, dim: 4])\ny = forward(x, w)\n",
    );
    assert_eq!(msgs.len(), 1, "exactly one error: {msgs:?}");
    assert!(
        msgs[0].contains("dimIn` is 9 on one side and 3"),
        "got: {}",
        msgs[0]
    );
}

#[test]
fn recursive_functions_do_not_hang() {
    let msgs = messages("fn f(x) {\n  return f(x)\n}\ny = f(randn([dim: 2]))\n");
    assert!(
        msgs.len() <= 1,
        "recursion is capped, no explosion: {msgs:?}"
    );
}
