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
fn tensor_axes_are_tracked_through_reductions() {
    // `tensor(data, axes: [...])` declares its axes by name — a reduction over
    // one of them is exactly what the named-axis system exists to check.
    let msgs = messages(
        "rows = 2\ncols = 3\ngrid = tensor([[1, 2, 3], [4, 5, 6]], axes: [rows, cols])\nprint(mean(grid, over: rows))\nprint(mean(grid, over: cols))\n",
    );
    assert!(
        msgs.is_empty(),
        "reductions over declared axes pass: {msgs:?}"
    );
}

#[test]
fn tensor_axes_catch_a_wrong_reduction() {
    // The academy promise: `over:` on an axis the tensor does not have is
    // caught before running — for tensor literals too.
    let msgs = messages(
        "rows = 2\ncols = 3\ngrid = tensor([[1, 2, 3], [4, 5, 6]], axes: [rows, cols])\nprint(mean(grid, over: bogus))\n",
    );
    assert!(
        msgs.iter().any(|m| m.contains("bogus")),
        "a wrong axis is caught: {msgs:?}"
    );
}

#[test]
fn tensors_of_unknown_shape_reduce_in_silence() {
    // A tensor of unknown shape (a bare parameter) reduces in silence — the
    // law applies: no false positive on unknowns.
    let msgs = messages("fn f(grid) {\n  print(mean(grid, over: rows))\n}\n");
    assert!(
        msgs.is_empty(),
        "no false positive on unknown shapes: {msgs:?}"
    );
}

#[test]
fn unknown_shapes_stay_silent() {
    // tensor() shapes are not tracked — no guesswork, no false positive.
    let msgs = messages("x = tensor([1, 2], axes: [tokens: 2])\ny = x.dot(x, over: [tokens])\n");
    assert!(msgs.is_empty(), "silence when shapes are unknown: {msgs:?}");
}

#[test]
fn planned_kernel_example_checks_clean() {
    // The grammar already reads kernels and the checker can validate this
    // file statically, but it is not runnable Galva yet — examples-planned/
    // holds it until custom kernels receive a roadmap milestone.
    let file = "../../examples-planned/kernel-norm.gva";
    let source = std::fs::read_to_string(file).expect("planned example exists");
    let parsed = galva_syntax::parser::parse_str(&source);
    assert!(!parsed.diagnostics.has_errors(), "{file} must parse");
    let mut checker = galva_types::Checker::new();
    checker.base_dir = std::path::Path::new(file).parent().map(|p| p.to_path_buf());
    checker.check_program(&parsed.program);
    let checked = galva_types::dedupe(checker.diagnostics);
    assert!(
        !checked.has_errors(),
        "{file} must check clean: {:?}",
        checked
            .items
            .iter()
            .map(|d| d.headline())
            .collect::<Vec<_>>()
    );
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
        "../../examples/mlp-std.gva",
        "../../examples/learn-linear.gva",
        "../../std/nn.gva",
        "../../std/optim.gva",
        "../../examples/academy/00-first-spark.gva",
        "../../examples/academy/01-labeled-boxes.gva",
        "../../examples/academy/02-tireless-loop.gva",
        "../../examples/academy/03-build-a-machine.gva",
        "../../examples/academy/04-decisions.gva",
        "../../examples/academy/10-first-grid.gva",
        "../../examples/academy/11-axes-are-names.gva",
        "../../examples/academy/12-the-dot.gva",
        "../../examples/academy/20-one-dial.gva",
        "../../examples/academy/21-xor-first-network.gva",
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

// ── `none` safety (SPEC §4.1, ADR 0007) ─────────────────────────────────────

fn none_errors(source: &str) -> usize {
    check_source(source)
        .items
        .iter()
        .filter(|d| d.code == Some("E0110"))
        .count()
}

#[test]
fn using_a_value_that_may_be_none_is_caught() {
    for source in [
        "x = none\ny = x + 1\n",
        "c = true\nx = none\nif c { x = 3 }\ny = x * 2\n",
        "c = true\ncfg = none\nif c { cfg = { a: 1 } }\nprint(cfg.a)\n",
        "best = none\nfor s in [1, 2] { best = s }\nprint(best + 1)\n",
        "c = true\nx = none\nif c { x = 3 }\nif x == none { print(x + 1) }\n",
        "c = true\nx = none\nif c { x = 1 }\nx += 1\n",
        "c = true\nf = none\nif c { f = 1 }\nf()\n",
        "x = none\nprint(-x)\n",
        "c = true\nxs = none\nif c { xs = [1] }\nprint(xs[0])\n",
        "c = true\nxs = none\nif c { xs = [1] }\nfor v in xs { print(v) }\n",
    ] {
        assert_eq!(
            none_errors(source),
            1,
            "exactly one E0110 expected for:\n{source}"
        );
    }
}

#[test]
fn checked_values_pass_in_silence() {
    for source in [
        "c = true\nx = none\nif c { x = 3 }\nif x != none { print(x + 1) }\n",
        "c = true\nx = none\nif c { x = 3 }\nprint((x ?? 0) + 1)\n",
        "fn f(c) {\n  x = none\n  if c { x = 3 }\n  if x == none { return 0 }\n  return x + 1\n}\nprint(f(true))\n",
        "c = true\nx = none\nif c { x = 3 }\nif x != none and x > 1 { print(x) }\n",
        "best = none\nfor s in [3, 1] {\n  if best == none or s < best { best = s }\n}\nprint(best ?? 0)\n",
        "c = true\nx = none\nif c { x = 3 }\nif x == none { print(0) } else { print(x + 1) }\n",
        "x = none\nx = 5\nprint(x + 1)\n",
        "c = true\nx = none\nif c { x = 3 }\nif not (x == none) { print(x + 1) }\n",
        "x = none\nprint(x)\nprint(\"{x}\")\nprint(x == none)\n",
        "fn g(v) {\n  if v == none { return 0 }\n  return v + 1\n}\nprint(g(none))\nprint(g(2))\n",
        "c = true\nx = none\nif c { x = 3 }\nwhile x != none {\n  print(x + 1)\n  x = none\n}\n",
        "x = none\nfor s in [1, 2] {\n  if s == 2 {\n    x = s\n    break\n  }\n}\nprint(x ?? 0)\n",
    ] {
        let msgs = messages(source);
        assert!(
            msgs.is_empty(),
            "no errors expected for:\n{source}\ngot: {msgs:?}"
        );
    }
}

#[test]
fn optional_types_do_not_cross_calls_yet() {
    // ADR 0007's documented limit: a parameter that receives `none` is
    // unchecked inside the body — silence, never a guess.
    assert!(messages("fn h(a) = a + 1\nprint(h(2))\nprint(h(none) ?? 0)\n").is_empty());
}

#[test]
fn the_none_diagnostic_explains_where_and_why() {
    let source = "ready = true\nlr = none\nif ready { lr = 0.1 }\nstep = lr * 2\n";
    let diagnostics = check_source(source);
    let rendered: Vec<String> = diagnostics
        .items
        .iter()
        .map(|d| {
            galva_diagnostics::render(
                d,
                source,
                "train.gva",
                galva_diagnostics::ColorChoice::Never,
            )
            .text
        })
        .collect();
    insta::assert_snapshot!(rendered.join("\n"));
}

// ── Units of measure (SPEC §11, ADR 0008) ───────────────────────────────────

fn unit_errors(source: &str, code: &str) -> usize {
    check_source(source)
        .items
        .iter()
        .filter(|d| d.code == Some(code))
        .count()
}

#[test]
fn mismatched_units_in_addition_are_caught() {
    for source in [
        // time + voltage, the spec's own example
        "x = 20ms + 5mV\n",
        // a bare number has no dimension — silently treating it as ms is the bug
        "tau = 20ms\ny = tau + 5\n",
        "tau = 20ms\ny = 5 + tau\n",
        // mismatch through variables and flow
        "tau = 20ms\nv = 5mV\nx = tau + v\n",
        // a unit error deep inside a function call is caught at the call
        "fn step(dt, dv) = dt + dv\nx = step(20ms, 5mV)\n",
        // comparisons cannot order unlike quantities
        "if 20ms < 5mV { print(1) }\n",
        "if 1s >= 1m { print(1) }\n",
        // modulo follows addition
        "x = 20ms % 5mV\n",
        // a composite unit still mismatches what it is not: V/s is not V
        "v = 5mV / 20ms\nz = v + 1V\n",
    ] {
        assert_eq!(
            unit_errors(source, "E0112"),
            1,
            "exactly one E0112 expected for:\n{source}"
        );
    }
}

#[test]
fn unknown_unit_suffixes_are_caught() {
    for source in [
        "x = 5xyz\n",
        "x = 5M\n", // a prefix alone is not a unit
    ] {
        assert_eq!(
            unit_errors(source, "E0111"),
            1,
            "exactly one E0111 expected for:\n{source}"
        );
    }
}

#[test]
fn sound_unit_arithmetic_passes() {
    for source in [
        // same dimension, any prefix
        "tau = 20ms\ny = tau + 5ms\n",
        "tau = 20ms\ny = tau + 5s\n",
        "x = 20ms - 1s\n",
        // composition through multiplication and division
        "v = 5mV / 20ms\n",
        "x = 5Nm\ny = x / 1m\n", // torque over length is a force — fine, it composes
        "tau = 20ms\nx = tau * 2\nx = tau / 4\n",
        "area = (3m) ** 2\n",
        // modulo within one dimension
        "x = 20ms % 5ms\n",
        // comparisons inside one dimension
        "if 20ms < 1s { print(1) }\n",
        // angles convert freely
        "x = 0.5rad + 90deg\n",
        // multiplicative and prefixed units parse
        "x = 10MOhm\ny = 16kHz\nz = 5us\n",
        // equality stays lenient across dimensions (defined on everything)
        "print(20ms == 5mV)\n",
        // percent is dimensionless
        "x = 10% + 5\n",
        // a quantity divided down to dimensionless is a plain number
        "x = 1s / 1s\ny = x + 5\n",
        "x = (3m) / (2m) * 4\n",
        // units flow through calls with the arguments' real types
        "fn decay(dt) = dt / 2\nx = decay(20ms) + 1s\n",
        // unknown stays silent — a parameter's unit is not knowable
        "fn half(x) = x / 2\ny = half(20ms)\n",
    ] {
        let msgs = messages(source);
        assert!(
            msgs.is_empty(),
            "no errors expected for:\n{source}\ngot: {msgs:?}"
        );
    }
}

#[test]
fn the_unit_mismatch_diagnostic_explains_in_plain_words() {
    let source = "tau = 20ms\nrest = -65mV\nt = tau + rest\n";
    let diagnostics = check_source(source);
    let rendered: Vec<String> = diagnostics
        .items
        .iter()
        .map(|d| {
            galva_diagnostics::render(
                d,
                source,
                "neuron.gva",
                galva_diagnostics::ColorChoice::Never,
            )
            .text
        })
        .collect();
    insta::assert_snapshot!(rendered.join("\n"));
}

// ── Checked annotations (SPEC §5.1, ADR 0009) ───────────────────────────────

fn annotation_errors(source: &str) -> Vec<String> {
    check_source(source)
        .items
        .iter()
        .filter(|d| d.code == Some("E0113") || d.code == Some("E0114"))
        .map(|d| d.headline())
        .collect()
}

#[test]
fn argument_type_must_honor_the_annotation() {
    for source in [
        // a number where text is declared
        "fn f(x: text) = x\nprint(f(1))\n",
        // a float where an integer is declared
        "fn f(x: i64) = x\nprint(f(1.5))\n",
        // none to a non-optional parameter — the cross-call hole closes
        "fn f(x: text) = x\nprint(f(none))\n",
        "c = true\nv = none\nif c { v = \"a\" }\nfn f(x: text) = x\nprint(f(v))\n",
        // wrong units
        "fn decay(dt: ms) = dt\nprint(decay(5mV))\n",
        "fn decay(dt: ms) = dt\nprint(decay(5))\n",
        // wrong tensor axes
        "fn f(x: [tokens, dim]) = x\ny = randn([a: 2, b: 3])\nprint(f(y))\n",
        // pinned size violated
        "fn f(x: [dim: 64]) = x\ny = randn([dim: 32])\nprint(f(y))\n",
    ] {
        let errs = annotation_errors(source);
        assert_eq!(
            errs.len(),
            1,
            "exactly one annotation error expected for:\n{source}\ngot: {errs:?}"
        );
    }
}

#[test]
fn returns_must_honor_the_annotation() {
    for source in [
        "fn f() -> text {\n  return 1\n}\n",
        "fn f() -> ms {\n  return 5mV\n}\n",
        "fn f() -> text {\n  return none\n}\n",
    ] {
        let errs = annotation_errors(source);
        assert_eq!(
            errs.len(),
            1,
            "exactly one annotation error expected for:\n{source}\ngot: {errs:?}"
        );
    }
}

#[test]
fn unknown_type_names_are_caught() {
    let errs = annotation_errors("fn f(x: tex) = x\nprint(f(\"a\"))\n");
    assert_eq!(errs.len(), 1, "exactly one E0114 expected, got: {errs:?}");
    assert!(
        errs[0].contains("tex"),
        "the message names the type: {}",
        errs[0]
    );
}

#[test]
fn annotated_bodies_are_checked_with_the_annotation() {
    // never called at all — the annotation still makes the body checkable:
    // a text parameter narrowed by the none check is fine, un-narrowed is not
    let bad = "fn f(x: text?) {\n  y = x + \"!\"\n}\n";
    assert_eq!(
        none_errors(bad),
        1,
        "un-narrowed optional param is a use of maybe-none"
    );
    let good = "fn f(x: text?) {\n  if x != none {\n    y = x + \"!\"\n  }\n}\n";
    assert!(
        messages(good).is_empty(),
        "narrowing works inside annotated bodies"
    );
    // units inside annotated bodies: mixing is caught without any call
    let bad_units = "fn f(dt: ms) {\n  y = dt + 5mV\n}\n";
    assert_eq!(
        unit_errors(bad_units, "E0112"),
        1,
        "unit errors are caught in annotated bodies"
    );
}

#[test]
fn sound_annotations_pass() {
    for source in [
        "fn f(x: text) = x\nprint(f(\"a\"))\n",
        // integer literal accepted where a float is declared
        "fn f(x: f32) = x\nprint(f(2))\nprint(f(2.5))\n",
        // none and plain values both fit an optional parameter
        "fn f(x: text?) = x ?? \"d\"\nprint(f(none))\nprint(f(\"a\"))\n",
        // units honored
        "fn decay(dt: ms) = dt\nprint(decay(20ms) == none)\n",
        "fn decay(dt: ms) = dt\nprint(decay(1s) == none)\n",
        // tensors by axis name, sizes free
        "fn f(x: [tokens, dim]) = x\ny = randn([tokens: 2, dim: 3])\nprint(f(y) == none)\n",
        "fn f(x: [dim: 64]) = x\ny = randn([dim: 64])\nprint(f(y) == none)\n",
        // return annotations satisfied
        "fn f() -> text {\n  return \"ok\"\n}\nprint(f())\n",
        // const with an annotation
        "const MAX: i64 = 1000\nprint(MAX)\n",
        // unknown arguments stay silent
        "fn g(u) = u\nfn f(x: text) = x\nprint(f(g(1)))\n",
    ] {
        let msgs = messages(source);
        assert!(
            msgs.is_empty(),
            "no errors expected for:\n{source}\ngot: {msgs:?}"
        );
    }
}

#[test]
fn the_annotation_diagnostic_points_at_both_sides() {
    let source = "fn decay(dt: ms) = dt\nstep = decay(5mV)\n";
    let diagnostics = check_source(source);
    let rendered: Vec<String> = diagnostics
        .items
        .iter()
        .map(|d| {
            galva_diagnostics::render(
                d,
                source,
                "neuron.gva",
                galva_diagnostics::ColorChoice::Never,
            )
            .text
        })
        .collect();
    insta::assert_snapshot!(rendered.join("\n"));
}

#[test]
fn layer_and_model_bodies_and_calls_are_checked() {
    let clean = "\
layer Linear(dimIn, dim) {
  w = weights([dimIn, dim])
  run(x) {
    return x.dot(w, over: [dimIn])
  }
}
l = Linear(4, 3)
y = l(randn([batch: 2, dimIn: 4]))
";
    assert!(messages(clean).is_empty(), "got: {:?}", messages(clean));

    let bad_body = "\
layer Bad(dimIn) {
  run(x) {
    return x + undefinedName
  }
}
";
    assert_eq!(messages(bad_body).len(), 1);

    let bad_ann = "\
layer Scaled(scale: f32) {
  run(x: text) {
    return x
  }
}
s = Scaled(\"wrong\")
r = s(123)
";
    assert_eq!(messages(bad_ann).len(), 2, "got: {:?}", messages(bad_ann));
}

#[test]
fn kernel_lambda_range_object_and_pipe_are_checked() {
    let kernel_clean = "\
kernel fastNorm(x: [tokens, dim], scale: [dim]) -> [tokens, dim] {
  parallel t in tokens {
    total = sum(d in dim) { x[t, d] ** 2 }
    for d in dim {
      out[t, d] = x[t, d] / sqrt(total / dim + 1e-5) * scale[d]
    }
  }
}
";
    assert!(
        messages(kernel_clean).is_empty(),
        "got: {:?}",
        messages(kernel_clean)
    );

    let bad_lambda = "f = x => x + missingVar\n";
    assert_eq!(messages(bad_lambda).len(), 1);

    let bad_range = "r = 20ms..5mV\n";
    assert_eq!(messages(bad_range).len(), 1);

    let bad_object = "o = { a: missingField }\n";
    assert_eq!(messages(bad_object).len(), 1);

    let bad_pipe = "\
fn f(x: text) = x
y = 42 -> f
";
    assert_eq!(messages(bad_pipe).len(), 1);
}
