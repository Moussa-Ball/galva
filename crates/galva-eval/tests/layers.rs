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

#[test]
fn repeat_in_member_position_builds_the_chain() {
    // The gpt-oss pattern: blocks alternate by iteration, the chain applies
    // every block in order, each block applying its lines in order.
    // Hand-computed: x=1 -> block0 (+10, ×2) = 22 -> block1 (+100, ×2) = 244
    // -> block2 (+10, ×2) = 508.
    let out = run(
        "layer Attn(sliding) {\n  run(x) {\n    if sliding {\n      return x + 10\n    }\n    return x + 100\n  }\n}\nlayer Expert() {\n  run(x) {\n    return x * 2\n  }\n}\nmodel Net(layers) {\n  blocks = repeat layers as i {\n    Attn(sliding: i % 2 == 0)\n    Expert()\n  }\n  run(tokens) {\n    return tokens -> blocks\n  }\n}\nnet = Net(3)\nprint(net(1))\n",
    )
    .expect("runs");
    assert_eq!(out, vec!["508"]);
}

#[test]
fn repeat_outside_a_layer_stays_a_plain_loop() {
    let out = run("total = 0\nrepeat 3 as i {\n  total += i\n}\nprint(total)\n").expect("runs");
    assert_eq!(out, vec!["3"]);
}

#[test]
fn a_chain_of_zero_blocks_is_the_identity() {
    let out = run(
        "layer N(n) {\n  blocks = repeat n as i {\n    Id()\n  }\n  run(x) {\n    return x -> blocks\n  }\n}\nlayer Id() {\n  run(x) {\n    return x\n  }\n}\nnet = N(0)\nprint(net(42))\n",
    )
    .expect("runs");
    assert_eq!(out, vec!["42"]);
}

#[test]
fn weights_initializes_scaled_trainable_tensors() {
    // The shape position reads axis names like every constructor; values are
    // small — scaled by sqrt(2 / (fan-in + fan-out)).
    let out = run("w = weights([a: 2, b: 2], seed: 5)\nprint(w)\n").expect("runs");
    assert_eq!(out.len(), 1);
    assert!(
        out[0].starts_with("tensor(a 2 × b 2)"),
        "weights produces a shaped tensor, got: {}",
        out[0]
    );
}

#[test]
fn weights_inside_a_layer_member_works() {
    let out = run(
        "layer L(dim) {\n  w = weights([dim], seed: 1)\n  run(x) {\n    return x\n  }\n}\nl = L(4)\nprint(l.w)\n",
    )
    .expect("runs");
    assert!(out[0].starts_with("tensor(dim 4)"), "got: {}", out[0]);
}

#[test]
fn member_write_from_outside_updates_the_construction_environment() {
    // The optimizer's path: `mlp.up.w = …` writes the one shared store —
    // the next call reads the update (ADR 0003 consequences).
    let out = run("layer MemberWrite() {
  w = weights([n: 2], seed: 1)
  run(x) { return w + x }
}
c = MemberWrite()
c.w = c.w + tensor([1.0, 1.0], axes: [n: 2])
print(c.w)
")
    .expect("runs");
    assert_eq!(out, vec!["tensor(n 2) [4.709, 1.684]"]);
}

#[test]
fn member_write_to_an_unknown_member_is_an_error() {
    let err = run("layer Small() {
  w = weights([n: 2], seed: 1)
  run(x) { return w }
}
c = Small()
c.nope = 3
")
    .expect_err("must fail");
    assert!(
        err.contains("no member or parameter `nope`"),
        "the error names the member: {err}"
    );
}

#[test]
fn member_write_is_visible_inside_run() {
    let out = run("layer Seen() {
  w = weights([n: 2], seed: 1)
  run(x) { return w }
}
c = Seen()
c.w = tensor([9.0, 9.0], axes: [n: 2])
print(c(tensor([0.0, 0.0], axes: [n: 2])))
")
    .expect("runs");
    assert_eq!(out, vec!["tensor(n 2) [9.000, 9.000]"]);
}
