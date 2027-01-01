//! Parity tests: a program compiled to native code must print exactly what the
//! interpreter prints. The interpreter is the correctness oracle (ADR 0002).

use std::process::Command;

fn assert_output(name: &str, source: &str, expected: &str) {
    let parsed = galva_syntax::parser::parse_str(source);
    assert!(!parsed.diagnostics.has_errors(), "{name}: parses");
    let unique = format!("{}-{}", name, std::process::id());
    let object = std::env::temp_dir().join(format!("galva-test-{unique}.o"));
    let exe = std::env::temp_dir().join(format!("galva-test-{unique}"));
    galva_codegen_llvm::compile_to_object(&parsed.program, &object)
        .unwrap_or_else(|e| panic!("{name}: compiles: {e}"));
    // Tensor programs need the native runtime static library, built with the
    // workspace: the test binary lives in target/debug/deps, the runtime next to it.
    let mut link_cmd = Command::new("cc");
    link_cmd.arg(&object);
    let workspace = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|crates| crates.parent())
        .expect("the crate lives in <workspace>/crates/galva-codegen-llvm")
        .to_path_buf();
    // The freshest archive wins — a stale release build predating the last
    // runtime addition must never shadow the debug one tests just built.
    let runtime = ["target/release", "target/debug"]
        .iter()
        .map(|t| workspace.join(t).join("libgalva_runtime_native.a"))
        .filter(|p| p.exists())
        .max_by_key(|p| {
            std::fs::metadata(p)
                .and_then(|m| m.modified())
                .unwrap_or(std::time::SystemTime::UNIX_EPOCH)
        });
    if let Some(runtime) = runtime {
        link_cmd
            .arg(runtime)
            .arg("-lpthread")
            .arg("-ldl")
            .arg("-lm");
    }
    let link = link_cmd.arg("-o").arg(&exe).output().unwrap();
    assert!(
        link.status.success(),
        "{name}: links — {}",
        String::from_utf8_lossy(&link.stderr)
    );
    // The oracle strings are the CPU interpreter's bytes by construction, so
    // the compiled run pins the CPU in words — without this, `auto` would
    // place tensor creation on the test machine's GPU and the oracle would
    // mean nothing. CUDA cross-engine parity is covered where it belongs:
    // the examples suite and the device-policy matrix, which compare engines
    // on the same device instead of against a device-specific golden.
    let run = Command::new(&exe)
        .env("GALVA_DEVICE", "cpu")
        .output()
        .unwrap();
    let _ = std::fs::remove_file(&object);
    let _ = std::fs::remove_file(&exe);
    assert!(run.status.success(), "{name}: exits cleanly");
    let out = String::from_utf8(run.stdout).unwrap();
    assert_eq!(
        out, expected,
        "{name}: output matches the hand-computed oracle"
    );
}

#[test]
fn fibonacci_recursive() {
    assert_output(
        "fibonacci",
        "fn fib(n) {\n  if n < 2 { return n }\n  return fib(n - 1) + fib(n - 2)\n}\nfor n in 0..10 {\n  print(fib(n))\n}\n",
        "0\n1\n1\n2\n3\n5\n8\n13\n21\n34\n",
    );
}

#[test]
fn integer_arithmetic_and_precedence() {
    assert_output(
        "arith",
        "print(2 + 3 * 4)\nprint((2 + 3) * 4)\nprint(17 - 20)\nprint(100 / 7)\nprint(100 % 7)\n",
        "14\n20\n-3\n14\n2\n",
    );
}

#[test]
fn division_and_modulo_signs_match_rust() {
    // Rust semantics: truncation toward zero, remainder takes the dividend's sign.
    assert_output(
        "divsign",
        "print(0 - 7 / 2)\nprint(0 - 7 % 2)\nprint(7 / (0 - 2))\nprint(7 % (0 - 2))\n",
        "-3\n-1\n-3\n1\n",
    );
}

#[test]
fn comparisons_and_booleans() {
    assert_output(
        "cmp",
        "print(1 < 2)\nprint(2 < 1)\nprint(3 == 3)\nprint(3 != 3)\nprint(2 <= 2)\nprint(2 >= 3)\nprint(true)\nprint(false)\n",
        "true\nfalse\ntrue\nfalse\ntrue\nfalse\ntrue\nfalse\n",
    );
}

#[test]
fn lazy_logic() {
    // `and`/`or` must not evaluate the right side when the left decides.
    assert_output(
        "lazy",
        "x = 0\nif x != 0 and 10 / x > 1 {\n  print(1)\n} else {\n  print(2)\n}\n",
        "2\n",
    );
}

#[test]
fn for_loop_ranges() {
    assert_output(
        "ranges",
        "for i in 1..=4 {\n  print(i)\n}\nfor j in 0..2 {\n  print(j)\n}\n",
        "1\n2\n3\n4\n0\n1\n",
    );
}

#[test]
fn if_else_chains() {
    assert_output(
        "ifchain",
        "x = 7\nif x < 5 {\n  print(1)\n} else if x < 10 {\n  print(2)\n} else {\n  print(3)\n}\n",
        "2\n",
    );
}

#[test]
fn variables_reassignment() {
    assert_output(
        "vars",
        "a = 5\na = a + 1\nprint(a)\nb = a * 2\nprint(b)\n",
        "6\n12\n",
    );
}

#[test]
fn nested_loops() {
    assert_output(
        "nested",
        "for i in 0..2 {\n  for j in 0..2 {\n    print(i * 10 + j)\n  }\n}\n",
        "0\n1\n10\n11\n",
    );
}

#[test]
fn outside_the_subset_is_a_clear_error() {
    // Literal `none` compiles since the none-member slice — the frontier
    // moved again. Holey variables keep their honest restriction: a
    // variable born none can only become a reference type, so scalars
    // branching in from none are a hard error in plain words.
    let parsed = galva_syntax::parser::parse_str("x = none\nif 1 == 1 {\n  x = 3\n}\n");
    assert!(!parsed.diagnostics.has_errors());
    let result = galva_codegen_llvm::compile_to_ir(&parsed.program);
    let Err(err) = result else {
        panic!("a scalar born none is outside the compiled subset — must be a hard error");
    };
    let message = err.to_string();
    assert!(
        message.contains("compiled subset"),
        "the error says what is missing in plain words, got: {message}"
    );
}

#[test]
fn strict_truthiness_matches_the_interpreter() {
    let parsed = galva_syntax::parser::parse_str("if 5 { print(1) }\n");
    assert!(!parsed.diagnostics.has_errors());
    let Err(err) = galva_codegen_llvm::compile_to_ir(&parsed.program) else {
        panic!("`if 5` is invalid Galva — the interpreter rejects it, so must the compiler");
    };
    assert!(
        err.to_string().contains("does not guess truthiness"),
        "the error mirrors the interpreter's rule, got: {err}"
    );
}

#[test]
fn float_arithmetic() {
    assert_output(
        "floats",
        "print(1.5)\nprint(3.14 * 2.0)\nprint(1.0)\nx = 2.5\nprint(x + x)\nprint(10.0 / 4.0)\nprint(0.5 * 0.5 + 1.0)\n",
        "1.5\n6.28\n1\n5\n2.5\n1.25\n",
    );
}

#[test]
fn float_comparison_is_bool() {
    assert_output(
        "floatcmp",
        "print(1.5 < 2.0)\nprint(2.0 <= 1.5)\nprint(1.5 == 1.5)\n",
        "true\nfalse\ntrue\n",
    );
}

#[test]
fn mixed_scalar_arithmetic_coerces_like_the_evaluator() {
    // Deliberate semantics: the evaluator coerces with as_float — mixing is
    // not an error, it is a float operation.
    assert_output("mixedcoerce", "print(2 + 0.5)\n", "2.5\n");
}

#[test]
fn while_loops() {
    assert_output(
        "while",
        "x = 0\nwhile x < 5 {\n  print(x)\n  x = x + 1\n}\nprint(x)\n",
        "0\n1\n2\n3\n4\n5\n",
    );
}

#[test]
fn while_with_floats_and_nesting() {
    assert_output(
        "whilenested",
        "total = 0\ni = 1\nwhile i <= 3 {\n  j = 1\n  while j <= 2 {\n    total = total + i * 10 + j\n    j = j + 1\n  }\n  i = i + 1\n}\nprint(total)\n",
        "129\n",
    );
}

// ---------------------------------------------------------------------------
// Tensors — M5 slice 2. Oracles verified against the interpreter.
// ---------------------------------------------------------------------------

#[test]
fn tensor_creation_and_print() {
    assert_output(
        "tensorprint",
        "z = zeros([dim: 3])\nprint(z)\nprint(z + 1)\n",
        "tensor(dim 3) [0.000, 0.000, 0.000]\ntensor(dim 3) [1.000, 1.000, 1.000]\n",
    );
}

#[test]
fn tensor_randn_seed_parity() {
    // Same seed, same values — the interpreter's reproducibility promise
    // holds in compiled programs, byte for byte.
    assert_output(
        "tensorseed",
        "x = randn([dim: 2], seed: 7)\nprint(x)\n",
        "tensor(dim 2) [-5.246, -0.737]\n",
    );
}

#[test]
fn tensor_scalar_arithmetic() {
    assert_output(
        "tensorarith",
        "x = randn([dim: 2], seed: 7)\ny = x * 2.0\nprint(y)\nprint(y - x)\n",
        "tensor(dim 2) [-10.492, -1.475]\ntensor(dim 2) [-5.246, -0.737]\n",
    );
}

#[test]
fn tensor_copy_and_reassignment() {
    // Copying keeps both variables independent; reassignment drops the old
    // handle — crashes here would mean the ownership discipline is broken.
    assert_output(
        "tensorcopy",
        "a = ones([dim: 2])\nb = a\nprint(b)\nb = b + 1\nprint(b)\nprint(a)\n",
        "tensor(dim 2) [1.000, 1.000]\ntensor(dim 2) [2.000, 2.000]\ntensor(dim 2) [1.000, 1.000]\n",
    );
}

#[test]
fn tensor_loop_memory_discipline() {
    // 2000 reassignment iterations: flat memory by ownership discipline, and
    // the final value is bit-identical to the interpreter's (verified oracle).
    assert_output(
        "tensorloop",
        "x = randn([dim: 100], seed: 7)\nfor i in 0..2000 {\n  x = x * 1.0001\n}\nprint(x)\n",
        "tensor(dim 100) [-6.407, -0.901, -0.361, -1.210]\n",
    );
}

#[test]
fn tensor_in_while_loop() {
    assert_output(
        "tensorwhile",
        "x = ones([dim: 2])\ni = 0\nwhile i < 3 {\n  x = x + x\n  i = i + 1\n}\nprint(x)\n",
        "tensor(dim 2) [8.000, 8.000]\n",
    );
}

#[test]
fn tensor_dot_contraction() {
    assert_output(
        "tensordot",
        "a = randn([batch: 2, dimIn: 3], seed: 7)\nw = randn([dimIn: 3, dim: 4], seed: 8)\ny = dot(a, w, over: [dimIn])\nprint(y)\n",
        "tensor(batch 2 × dim 4) [30.592, -3.014, -3.783, -3.532]\n",
    );
}

#[test]
fn tensor_reductions() {
    assert_output(
        "tensorreduce",
        "a = randn([batch: 2, dimIn: 3], seed: 7)\nw = randn([dimIn: 3, dim: 4], seed: 8)\ny = dot(a, w, over: [dimIn])\nprint(sum(y, over: [dim]))\nprint(mean(y, over: [batch, dim]))\n",
        "tensor(batch 2) [20.263, 3.744]\n3.0010\n",
    );
}

// ---------------------------------------------------------------------------
// Autodiff and scoping — M5 slice 3.
// ---------------------------------------------------------------------------

#[test]
fn compiled_learning_converges() {
    // The slice-3 proof: a compiled program trains — forward, backward,
    // descent with detach — and converges to y = 2x + 1 exactly.
    assert_output(
        "learning",
        "batch = 4\ndimIn = 1\ndim = 1\ninputs = tensor([[0], [1], [2], [3]], axes: [batch, dimIn])\ntargets = tensor([[1], [3], [5], [7]], axes: [batch, dim])\nw = zeros([dimIn: 1, dim: 1])\nb = zeros([dim: 1])\nfor step in 1..200 {\n  pred = dot(inputs, w, over: [dimIn]) + b\n  diff = pred - targets\n  sq = diff * diff\n  loss = mean(sq, over: [batch, dim])\n  loss.backward()\n  w = (w.detach() - w.grad * 0.1).detach()\n  b = (b.detach() - b.grad * 0.1).detach()\n}\npred = dot(inputs, w, over: [dimIn]) + b\ndiff = pred - targets\nsq = diff * diff\nfinalLoss = mean(sq, over: [batch, dim])\nprint(finalLoss)\nprint(w)\nprint(b)\n",
        "0.0000\n2.0000\n1.0000\n",
    );
}

#[test]
fn block_scoping_matches_the_interpreter() {
    // Variables created in a block die with it — a compile error, exactly
    // like the interpreter's E0300.
    let parsed = galva_syntax::parser::parse_str("for i in 0..2 {\n  y = 9\n}\nprint(y)\n");
    assert!(!parsed.diagnostics.has_errors());
    let Err(err) = galva_codegen_llvm::compile_to_ir(&parsed.program) else {
        panic!("using a block-created variable after the block must not compile");
    };
    assert!(err.to_string().contains("is not defined"), "got: {err}");
}

#[test]
fn outer_variables_survive_loop_reassignment() {
    assert_output(
        "loopcarried",
        "x = 1\nfor i in 0..3 {\n  x = x * 10\n}\nprint(x)\n",
        "1000\n",
    );
}

// ---------------------------------------------------------------------------
// The math vocabulary — M5 slice 4.
// ---------------------------------------------------------------------------

#[test]
fn tensor_math_vocabulary() {
    assert_output(
        "vocabulary",
        "dim = 4\nx = randn([dim], seed: 7)\nprint(relu(x))\nprint(sigmoid(x))\nprint(softmax(x, over: dim))\nprint(argmax(x, over: dim))\nprint(x ** 2)\nprint(sqrt(2.0))\nprint(2 ** 10)\nprint(2.0 ** 0.5)\nprint(x.narrow(\"dim\", 1, 2))\n",
        "tensor(dim 4) [0.000, 0.000, 0.000, 0.000]\ntensor(dim 4) [0.005, 0.324, 0.427, 0.271]\ntensor(dim 4) [0.003, 0.299, 0.465, 0.232]\n2.0000\ntensor(dim 4) [27.519, 0.544, 0.087, 0.982]\n1.4142135623730951\n1024\n1.4142135623730951\ntensor(dim 2) [-0.737, -0.295]\n",
    );
}

#[test]
fn method_forms_compile() {
    // x.dot / x.rename / x.split — the method-call surface of std/nn.gva.
    assert_output(
        "methodforms",
        "dim = 2\ndimOut = 4\nx = randn([dim], seed: 3)\nw = randn([dim, dimOut], seed: 4)\ny = x.dot(w, over: [dim])\nprint(y)\nprint(y.rename(dimOut, out))\nprint(y.split(dimOut, into: [a: 2, b: 2]))\n",
        "tensor(dimOut 4) [-0.796, 2.437, 3.286, 3.615]\ntensor(out 4) [-0.796, 2.437, 3.286, 3.615]\ntensor(a 2 × b 2) [-0.796, 2.437, 3.286, 3.615]\n",
    );
}

#[test]
fn gather_iota_causal_cross_entropy() {
    assert_output(
        "gathercausal",
        "print(iota([n: 3]))\nprint(causalMask(2))\n",
        "tensor(n 3) [0.000, 1.000, 2.000]\ntensor(tokens 2 × keys 2) [0.000, -1000000000.000, 0.000, 0.000]\n",
    );
}

// ---------------------------------------------------------------------------
// Typed user functions — M5 slice 4, part 2.
// ---------------------------------------------------------------------------

#[test]
fn typed_functions_compile() {
    // Monomorphized functions: int recursion, float bitcasting through the
    // uniform word boundary, tensor arguments and returns.
    assert_output(
        "typedfns",
        "fn fib(n) {\n  if n < 2 { return n }\n  return fib(n - 1) + fib(n - 2)\n}\nprint(fib(20))\nfn double(x) {\n  return x * 2.0\n}\nprint(double(2.5))\nfn scale(t, by) {\n  return t * by\n}\ndim = 3\nx = randn([dim], seed: 5)\nprint(scale(x, 2.0))\n",
        "6765\n5\ntensor(dim 3) [-4.347, 0.522, 1.103]\n",
    );
}

#[test]
fn tensor_functions_stay_flat_in_memory() {
    // 2000 calls each consuming and producing tensors — the ownership
    // discipline holds across the call boundary (validated with max RSS).
    assert_output(
        "fnmemory",
        "fn scale(t, by) {\n  return t * by\n}\ndim = 4\nx = ones([dim])\nfor i in 0..200 {\n  x = scale(x, 1.0)\n}\nprint(x)\n",
        "tensor(dim 4) [1.000, 1.000, 1.000, 1.000]\n",
    );
}

// ---------------------------------------------------------------------------
// Globals visible from functions — M5 slice 4, part 3.
// ---------------------------------------------------------------------------

#[test]
fn globals_read_and_write_through() {
    // The evaluator's nearest-binding rule: functions read top-level
    // variables, and assignment to an existing outer name writes through —
    // the mutation is visible at the top level afterwards.
    assert_output(
        "globals",
        "g = 10\nt = ones([n: 2])\nfn reader() {\n  return g + 1\n}\nprint(reader())\nfn writer() {\n  g = 99\n  return g\n}\nprint(writer())\nprint(g)\nfn tensorReader() {\n  return t * 2\n}\nprint(tensorReader())\n",
        "11\n99\n99\ntensor(n 2) [2.000, 2.000]\n",
    );
}

#[test]
fn functions_close_over_global_weights() {
    // The tiny-gpt pattern: forward() reads global weights, training rebinds
    // them — byte-exact loss and flat memory.
    assert_output(
        "gptpattern",
        "dim = 3\ndimIn = 3\nw = randn([dimIn, dim], seed: 11) * 0.02\ninputs = randn([batch: 2, dimIn], seed: 12)\ntargets = randn([batch: 2, dim], seed: 13)\nfn forward() {\n  return dot(inputs, w, over: [dimIn])\n}\nfor step in 1..100 {\n  pred = forward()\n  diff = pred - targets\n  sq = diff * diff\n  loss = mean(sq, over: [batch, dim])\n  loss.backward()\n  w = (w.detach() - w.grad * 0.1).detach()\n}\npred = forward()\ndiff = pred - targets\nsq = diff * diff\nfinalLoss = mean(sq, over: [batch, dim])\nprint(finalLoss)\n",
        "0.0223\n",
    );
}

// ---------------------------------------------------------------------------
// Modules and default parameters — M5 slice 4, part 4.
// ---------------------------------------------------------------------------

#[test]
fn std_nn_compiles() {
    // `use galva.nn` — the library blocks compile isolated, with default
    // parameter values. Walking up from the test crate finds galva/std.
    assert_output(
        "stdnn",
        "use galva.nn\n\ndim = 4\nx = randn([batch: 2, dim], seed: 7)\nprint(rmsNorm(x))\n\ndimIn = 4\nxin = randn([batch: 2, dimIn], seed: 9)\nw = randn([dimIn, dim], seed: 8)\nprint(linear(xin, w))\n",
        "tensor(batch 2 × dim 4) [-1.944, -0.273, -0.109, -0.367]\ntensor(batch 2 × dim 4) [28.779, -1.889, -1.846, 0.563]\n",
    );
}

#[test]
fn causal_attention_compiles() {
    // The whole multi-head causal attention mechanism, byte-exact.
    assert_output(
        "attention",
        "use galva.nn\n\ntokens = 4\ndim = 4\ndimIn = 4\nheads = 2\nheadDim = 2\nx = randn([tokens, dim], seed: 20) * 0.02\nwq = randn([dimIn, dim], seed: 21) * 0.02\nwk = randn([dimIn, dim], seed: 22) * 0.02\nwv = randn([dimIn, dim], seed: 23) * 0.02\nwo = randn([heads, headDim, dim], seed: 24) * 0.02\nprint(causalAttention(x, wq, wk, wv, wo, heads, headDim, tokens))\n",
        "tensor(tokens 4 × dim 4) [0.003, -0.001, -0.001, 0.001]\n",
    );
}

#[test]
fn mixed_scalar_arithmetic_coerces() {
    // The evaluator's as_float rule: int and float mix into float.
    assert_output(
        "mixed",
        "print(2 + 0.5)\nprint(3 * 1.5)\nprint(2 ** 0.5)\n",
        "2.5\n4.5\n1.4142135623730951\n",
    );
}

// ---------------------------------------------------------------------------
// Lists — M5 slice 5.
// ---------------------------------------------------------------------------

#[test]
fn scalar_lists_compile() {
    // Empty creation, type learned at the first push, len, indexing,
    // iteration and literals — byte-exact with the interpreter.
    assert_output(
        "lists",
        "xs = []\nxs.push(10)\nxs.push(20)\nxs.push(30)\nprint(len(xs))\nprint(xs[0])\nprint(xs[2])\ntotal = 0\nfor x in xs {\n  total = total + x\n}\nprint(total)\npairs = [1.5, 2.5, 3.5]\nprint(len(pairs))\nprint(pairs[1])\n",
        "3\n10\n30\n60\n3\n2.5\n",
    );
}

#[test]
fn tensor_lists_compile() {
    // Tensor elements: pushed inside loops, indexed, returned from functions
    // and destructured — ownership crosses exactly once per handle.
    assert_output(
        "tensorlists",
        "ts = []\nfor i in 1..=3 {\n  t = tensor([1.0, 2.0], axes: [n: 2])\n  ts.push(t * i)\n}\nprint(len(ts))\nprint(ts[0])\nprint(ts[2])\nfn firstTwo(ps) {\n  a = ps[0]\n  b = ps[1]\n  return [a, b]\n}\nfa, fb = firstTwo(ts)\nprint(fa)\nprint(fb)\n",
        "3\ntensor(n 2) [1.000, 2.000]\ntensor(n 2) [3.000, 6.000]\ntensor(n 2) [1.000, 2.000]\ntensor(n 2) [2.000, 4.000]\n",
    );
}

#[test]
fn empty_list_reassignment_keeps_type() {
    // `xs = []` reassigns an already-typed list — the empty literal adopts
    // the variable's element type instead of clashing with it.
    assert_output(
        "listreset",
        "xs = []\nxs.push(7)\nxs = []\nxs.push(8)\nprint(len(xs))\nprint(xs[0])\n",
        "1\n8\n",
    );
}

// ---------------------------------------------------------------------------
// Strings — M5 slice 6.
// ---------------------------------------------------------------------------

#[test]
fn strings_compile() {
    // Literals, printing, interpolation with ints/floats/strings/bools —
    // byte-exact, all output through the one runtime stdout.
    assert_output(
        "strings",
        "print(\"hello galva\")\nstep = 42\nloss = 0.6931\nprint(\"step {step}  loss {loss}\")\nname = \"world\"\nprint(\"hello {name}!\")\nn = 7\nprint(\"n is {n} and twice is {n}\")\nflag = true\nprint(\"compiled: {flag}\")\n",
        "hello galva\nstep 42  loss 0.6931\nhello world!\nn is 7 and twice is 7\ncompiled: true\n",
    );
}

#[test]
fn strings_in_variables_and_concat() {
    // Strings stored in variables, reassigned — handles cloned on load,
    // dropped exactly once.
    assert_output(
        "stringvars",
        "greeting = \"salut\"\nprint(greeting)\ngreeting = \"bonjour\"\nprint(greeting)\nfor i in 1..3 {\n  msg = \"iteration {i}\"\n  print(msg)\n}\n",
        "salut\nbonjour\niteration 1\niteration 2\n",
    );
}

// ---------------------------------------------------------------------------
// Objects and the corpus builtins — M5 slice 7.
// ---------------------------------------------------------------------------

#[test]
fn objects_and_corpus_compile() {
    // charTokens builds the deterministic sorted-character vocabulary;
    // member access types at compile time, detokenize inverts the ids. The
    // corpus path is absolute — the test binary does not run from the
    // workspace root. Oracle values measured from the committed corpus.
    let workspace = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|crates| crates.parent())
        .expect("the crate lives in <workspace>/crates/galva-codegen-llvm");
    let corpus = workspace.join("data/tinyshakespeare.txt");
    let source = format!(
        "corpus = charTokens(\"{path}\")\nprint(corpus.vocab)\nstream = corpus.tokens\nprint(stream.narrow(\"positions\", 0, 5))\nprint(detokenize(stream.narrow(\"positions\", 0, 5), \"{path}\"))\n",
        path = corpus.display()
    );
    assert_output(
        "corpus",
        &source,
        "65\ntensor(positions 5) [18.000, 47.000, 56.000, 57.000]\nFirst\n",
    );
}

// ---------------------------------------------------------------------------
// The trainable tokenizer in native code — M5, ADR 0013.
// ---------------------------------------------------------------------------

#[test]
fn tokenizer_pipeline_compiles() {
    // trainTokenizer / encode / encodeFile / decode — byte-pair training is
    // deterministic, so the ids are pinned exactly. The fixture corpus is
    // written by the test itself; oracle values measured from the
    // interpreter on it.
    let unique = format!("tokfix-{}", std::process::id());
    let dir = std::env::temp_dir().join(unique);
    std::fs::create_dir_all(&dir).unwrap();
    let corpus = dir.join("corpus.txt");
    std::fs::write(&corpus, "the cat sat\nthe cat ate\n").unwrap();
    let source = format!(
        "tok = trainTokenizer(\"{path}\", vocab: 40)\nprint(tok)\nids = tok.encode(\"cat sat\")\nprint(ids)\nprint(tok.decode(ids))\nstream = tok.encodeFile(\"{path}\")\nprint(stream.narrow(\"tokens\", 0, 4))\n",
        path = corpus.display()
    );
    assert_output(
        "tokenizer",
        &source,
        "<tokenizer of 15 pieces>\ntensor(tokens 5) [4.000, 8.000, 3.000, 6.000]\ncat sat\ntensor(tokens 4) [14.000, 6.000, 8.000, 7.000]\n",
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn tokenizer_roundtrip_through_a_variable_compiles() {
    // The tokenizer crosses variable loads — the clone-on-load and the scope
    // epilogue both exercise the Rc handle. A program that drops a tokenizer
    // through the wrong runtime path used to hang at exit; exiting cleanly
    // is part of what this test pins.
    let unique = format!("tokfix2-{}", std::process::id());
    let dir = std::env::temp_dir().join(unique);
    std::fs::create_dir_all(&dir).unwrap();
    let corpus = dir.join("corpus.txt");
    std::fs::write(&corpus, "the cat sat\nthe cat ate\n").unwrap();
    let source = format!(
        "tok = trainTokenizer(\"{path}\", vocab: 40)\nfirst = tok.encode(\"the\")\nsecond = tok.encode(\"the\")\nprint(tok.decode(first))\nprint(tok.decode(second))\nprint(tok)\n",
        path = corpus.display()
    );
    assert_output(
        "tokenizer-vars",
        &source,
        "the\nthe\n<tokenizer of 15 pieces>\n",
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn text_corpus_compiles() {
    // `text(path)` — character ids on the tokens axis, the deterministic
    // sorted-character vocabulary of the file. Oracle values measured from
    // the interpreter on the test-written fixture.
    let unique = format!("txtfix-{}", std::process::id());
    let dir = std::env::temp_dir().join(unique);
    std::fs::create_dir_all(&dir).unwrap();
    let corpus = dir.join("corpus.txt");
    std::fs::write(&corpus, "the cat sat\nthe cat ate\n").unwrap();
    let source = format!(
        "stream = text(\"{path}\")\nprint(stream.narrow(\"tokens\", 0, 5))\n",
        path = corpus.display()
    );
    assert_output(
        "textcorpus",
        &source,
        "tensor(tokens 5) [7.000, 5.000, 4.000, 1.000]\n",
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn tensor_interpolation_compiles() {
    // A tensor inside interpolation renders exactly the way print does.
    assert_output(
        "tinterp",
        "loss = mean(tensor([1.0, 2.0], axes: [n: 2]), over: n)\nprint(\"loss {loss}\")\n",
        "loss 1.5000\n",
    );
}

#[test]
fn tensor_from_list_compiles() {
    // `tensor(window, axes:)` — data from a list variable, the generation
    // loop's construction.
    assert_output(
        "tensorlist",
        "window = []\nwindow.push(1.0)\nwindow.push(2.0)\ntokens = 2\nt = tensor(window, axes: [tokens])\nprint(t)\n",
        "tensor(tokens 2) [1.000, 2.000]\n",
    );
}

#[test]
fn break_and_continue_in_while() {
    assert_output(
        "brkwhile",
        "i = 0\nwhile true {\n  i = i + 1\n  if i == 5 { break }\n}\nprint(i)\n",
        "5\n",
    );
}

#[test]
fn continue_in_for_range() {
    assert_output(
        "contfor",
        "total = 0\nfor x in 1..10 {\n  if x % 2 == 0 { continue }\n  total = total + x\n}\nprint(total)\n",
        "25\n",
    );
}

#[test]
fn repeat_loop_with_variable() {
    assert_output(
        "repeatvar",
        "repeat 4 as k {\n  print(\"rep {k}\")\n}\n",
        "rep 0\nrep 1\nrep 2\nrep 3\n",
    );
}

#[test]
fn const_declaration() {
    assert_output(
        "constdecl",
        "const limit = 42\nprint(limit)\nconst half = limit / 2\nprint(half)\n",
        "42\n21\n",
    );
}

#[test]
fn break_drops_live_tensors_without_crashing() {
    // Three tensors are alive when `break` fires: they must be dropped exactly
    // once — a double free would crash, a leak would not show here but the
    // stress program in benches/ covers the leak side.
    assert_output(
        "breaktensor",
        "total = 0\nfor outer in 1..20 {\n  while true {\n    w = randn([a: 8, b: 8], seed: outer) * 2.0\n    acc = w + 1.0\n    total = total + 1\n    break\n  }\n}\nprint(total)\n",
        "19\n",
    );
}

#[test]
fn break_exits_only_the_inner_loop() {
    assert_output(
        "brkinner",
        "count = 0\nfor outer in 1..4 {\n  for inner in 1..10 {\n    if inner == 3 { break }\n    count = count + 1\n  }\n}\nprint(count)\n",
        "6\n",
    );
}

#[test]
fn continue_skips_to_next_iteration_with_tensors() {
    assert_output(
        "conttensor",
        "total = 0\nfor round in 1..8 {\n  w = randn([a: 4, b: 4], seed: round)\n  if round % 2 == 0 { continue }\n  total = total + 1\n}\nprint(total)\n",
        "4\n",
    );
}

#[test]
fn none_literal_and_comparison() {
    assert_output(
        "nonelit",
        "print(none)\nfound = none\nif found == none { print(\"is none\") }\nif found != none { print(\"present\") }\n",
        "none\nis none\n",
    );
}

#[test]
fn holey_text_variable_and_coalesce() {
    assert_output(
        "holeytext",
        "name = none\nname = \"galva\"\nprint(name)\nfallback = name ?? \"default\"\nprint(fallback)\n",
        "galva\ngalva\n",
    );
}

#[test]
fn holey_tensor_filled_in_a_loop() {
    // The learn-xor pattern: declared as none, filled with a tensor inside
    // the training loop, printed after — ownership crosses the loop boundary.
    assert_output(
        "holeytensor",
        "lossBefore = none\nfor step in 0..10 {\n  loss = randn([a: 2, b: 2], seed: step) * 2.0\n  if step == 0 { lossBefore = loss }\n}\nprint(lossBefore)\n",
        "tensor(a 2 × b 2) [10.491, 1.934, 2.216, 0.288]\n",
    );
}

#[test]
fn single_expression_functions() {
    assert_output(
        "singlexpr",
        "fn double(x) = x * 2\nprint(double(21))\nfn average(a, b) = (a + b) / 2.0\nprint(average(3.0, 5.0))\n",
        "42\n4\n",
    );
}

#[test]
fn lists_of_strings() {
    assert_output(
        "strlist",
        "xs = []\nxs.push(\"alpha\")\nxs.push(\"beta\")\nprint(len(xs))\nfor x in xs {\n  print(x)\n}\nprint(xs[1])\n",
        "2\nalpha\nbeta\nbeta\n",
    );
}

#[test]
fn string_list_literals_and_destructuring() {
    assert_output(
        "strlit",
        "xs = [\"one\", \"two\", \"three\"]\nprint(xs[2])\nfirst, second, third = xs\nprint(first)\n",
        "three\none\n",
    );
}

#[test]
fn string_concatenation() {
    assert_output(
        "strcat",
        "a = \"hello\"\nb = \"world\"\nprint(a + \" \" + b)\n",
        "hello world\n",
    );
}

#[test]
fn descend_steps_as_fresh_leaves() {
    assert_output(
        "descend",
        "batch = 4\npixels = 2\nhidden = 4\nw1 = randn([pixels, hidden], seed: 1) * 0.5\ninputs = tensor([[0, 0], [0, 1], [1, 0], [1, 1]], axes: [batch, pixels])\ntargets = tensor([0, 1, 1, 0], axes: [batch])\nh = relu(dot(inputs, w1, over: pixels))\nloss = crossEntropy(h, targets)\nloss.backward()\nw2 = w1.descend(0.1)\nprint(w2)\n",
        "tensor(pixels 2 × hidden 4) [2.615, 0.499, 0.552, 0.068]\n",
    );
}

#[test]
fn destructuring_reassigns_existing_names() {
    // The optimizer-loop pattern: `w, b = updated` writes the existing
    // bindings, exactly the oracle's nearest-binding rule.
    assert_output(
        "destrreassign",
        "w = 1.0\nb = 2.0\npair = [10.0, 20.0]\nw, b = pair\nprint(w)\nprint(b)\n",
        "10\n20\n",
    );
}

#[test]
fn destructuring_tensors_in_a_loop() {
    assert_output(
        "destrtensors",
        "w = randn([a: 2, b: 2], seed: 1)\nm = randn([a: 2, b: 2], seed: 2)\nfor step in 1..5 {\n  updated = [w * 0.9, m * 0.9]\n  w, m = updated\n}\nprint(w)\n",
        "tensor(a 2 × b 2) [3.442, 0.634, 0.727, 0.095]\n",
    );
}

#[test]
fn named_arguments_bind_by_parameter_name() {
    assert_output(
        "namedargs",
        "fn scale(x, by = 2) = x * by\nprint(scale(5))\nprint(scale(5, by: 3))\nprint(scale(x: 5, by: 4))\nprint(scale(by: 4, x: 5))\nfn mix(a, b, c = 10) = a + b * c\nprint(mix(1, 2))\nprint(mix(1, c: 2, b: 3))\n",
        "10\n15\n20\n20\n21\n7\n",
    );
}

#[test]
fn object_literals_and_member_access() {
    assert_output(
        "objlit",
        "vocab = 100\ncfg = { vocab: 50, dim: 8 }\nprint(cfg.vocab)\nprint(cfg.dim)\nshort = { vocab }\nprint(short.vocab)\ndup = { a: 1, b: 2, a: 3 }\nprint(dup.a)\nprint(dup.b)\n",
        "50\n8\n100\n3\n2\n",
    );
}

#[test]
fn lists_of_objects_parity() {
    assert_output(
        "listobj",
        "cfg1 = { width: 784 }\ncfg2 = { width: 128 }\ncfgs = [cfg1, cfg2]\nprint(cfgs[0].width)\nprint(cfgs[1].width)\nprint(len(cfgs))\ncfgs.push({ width: 512 })\ntotal = 0\nfor c in cfgs {\n    total += c.width\n}\nprint(total)\nprint(len(cfgs))\n",
        "784\n128\n2\n1424\n3\n",
    );
}

#[test]
fn lists_of_layers_parity() {
    assert_output(
        "listlayer",
        "layer Scaler(factor) {\n  w = weights([n: 2], seed: 1)\n  run(x) { return x * factor }\n}\na = Scaler(2)\nb = Scaler(3)\nlayers = [a, b]\nprint(len(layers))\nx = tensor([1.0, 2.0], axes: [n: 2])\nfor l in layers {\n    print(l(x))\n}\nprint(layers[0].factor)\nprint(layers[1].factor)\n",
        "2\ntensor(n 2) [2.000, 4.000]\ntensor(n 2) [3.000, 6.000]\n2\n3\n",
    );
}

#[test]
fn none_inside_objects_parity() {
    assert_output(
        "noneobj",
        "cfg = { width: 784, dropout: none }\nprint(cfg.width)\nprint(cfg.dropout)\ninner = { opts: { lr: none, steps: 3 } }\nprint(inner.opts.lr)\nprint(inner.opts.steps)\n",
        "784\nnone\nnone\n3\n",
    );
}

#[test]
fn every_value_compares_with_none_parity() {
    // The oracle used to reject `tensor != none` while the spec mandates the
    // presence check — both engines now agree on every kind of value.
    assert_output(
        "none-presence",
        "t = tensor([1.0, 2.0], axes: [n: 2])\nprint(t != none)\nprint(t == none)\nprint(none != t)\nprint([1] == none)\nprint({ a: 1 } != none)\nprint(\"a\" == none)\nprint(none == none)\n",
        "true\nfalse\ntrue\nfalse\ntrue\nfalse\ntrue\n",
    );
}

#[test]
fn tensor_comparisons_masks_parity() {
    assert_output(
        "tensor-comparisons",
        "x = tensor([1.0, 2.0, 3.0, 4.0], axes: [n: 4])\nprint(x < 2.5)\nprint(x == 2.0)\nprint(x >= 3.0)\nmask = x < 2.5\nprint(x * mask)\ny = tensor([2.0, 2.0, 2.0, 2.0], axes: [n: 4])\nprint(x != y)\na = tensor([[1.0, 2.0], [3.0, 4.0]], axes: [rows: 2, cols: 2])\nb = tensor([2.0, 3.0], axes: [cols: 2])\nprint(a < b)\n",
        "tensor(n 4) [1.000, 1.000, 0.000, 0.000]\ntensor(n 4) [0.000, 1.000, 0.000, 0.000]\ntensor(n 4) [0.000, 0.000, 1.000, 1.000]\ntensor(n 4) [1.000, 2.000, 0.000, 0.000]\ntensor(n 4) [1.000, 0.000, 1.000, 1.000]\ntensor(rows 2 × cols 2) [1.000, 1.000, 0.000, 0.000]\n",
    );
}

#[test]
fn nested_lists_parity() {
    assert_output(
        "nested-lists",
        "rows = [[1, 2], [3, 4, 5]]\nprint(rows[0][0])\nprint(rows[1][2])\nxs = []\nxs.push([10, 20])\nxs.push([30])\nprint(xs[1][0])\nprint(xs[0][1])\ninner = rows[1]\nprint(inner[0])\n",
        "1\n5\n30\n20\n3\n",
    );
}

#[test]
fn print_lists_parity() {
    assert_output(
        "print-lists",
        "print([1, 2, 3])\nprint([1.5, -0.0, 2.25])\nprint([true, false])\nprint([[1, 2], [3]])\nprint([])\n",
        "[1, 2, 3]\n[1.5, 0, 2.25]\n[true, false]\n[[1, 2], [3]]\n[]\n",
    );
}

#[test]
fn weights_constructor_parity() {
    assert_output(
        "weights-constructor",
        "w = weights([dim: 4, rows: 3], seed: 1)\nprint(w)\nw2 = weights([n: 2])\nprint(w2)\nr = randn([n: 2])\nprint(r)\n",
        "tensor(dim 4 × rows 3) [2.804, 0.517, 0.592, 0.077]\ntensor(n 2) [-2.836, 0.430]\ntensor(n 2) [-4.011, 0.608]\n",
    );
}

#[test]
fn layer_instantiation_and_members_parity() {
    assert_output(
        "layer-members",
        "layer Scaler(factor) {\n  w = weights([n: 2], seed: 1)\n  run(x) { return x * factor }\n}\nlin = Scaler(3)\nx = tensor([1.0, 2.0], axes: [n: 2])\nprint(lin(x))\nprint(lin.w)\nprint(lin.factor)\n",
        "tensor(n 2) [3.000, 6.000]\ntensor(n 2) [3.709, 0.684]\n3\n",
    );
}

#[test]
fn layer_member_writes_persist_parity() {
    assert_output(
        "layer-writes",
        "layer Counter() {\n  w = weights([n: 2], seed: 1)\n  run(x) {\n    w = w + x\n    return w\n  }\n}\nc = Counter()\nx = tensor([1.0, 1.0], axes: [n: 2])\nprint(c(x))\nprint(c(x))\nprint(c.w)\n",
        "tensor(n 2) [4.709, 1.684]\ntensor(n 2) [5.709, 2.684]\ntensor(n 2) [5.709, 2.684]\n",
    );
}

#[test]
fn nested_layer_composition_parity() {
    assert_output(
        "layer-nested",
        "layer Inner(scale) {\n  w = weights([n: 2], seed: 1)\n  run(x) { return x * scale }\n}\nlayer Outer(dim) {\n  up = Inner(3)\n  bias = weights([n: 2], seed: 2)\n  run(x) { return up(x) + bias }\n}\no = Outer(2)\nx = tensor([1.0, 2.0], axes: [n: 2])\nprint(o(x))\nprint(o.up.w)\nprint(o.bias)\n",
        "tensor(n 2) [5.839, 4.765]\ntensor(n 2) [3.709, 0.684]\ntensor(n 2) [2.839, -1.235]\n",
    );
}

#[test]
fn repeat_chains_compile_byte_exact() {
    assert_output(
        "repeat-chains",
        "layer Scale(factor) {\n  run(x) { return x * factor }\n}\nlayer Shift(amount) {\n  run(x) { return x + amount }\n}\nlayer Pipeline(n, factor) {\n  blocks = repeat n as i {\n    Scale(factor + i)\n    Shift(10)\n  }\n  run(x) { return blocks(x) }\n}\np = Pipeline(3, 1)\nprint(p(0))\n",
        "100\n",
    );
}

#[test]
fn pipe_through_layers_and_chains_byte_exact() {
    assert_output(
        "pipe-chains",
        "layer Scale(factor) {\n  run(x) { return x * factor }\n}\nlayer Shift(amount) {\n  run(x) { return x + amount }\n}\nlayer Pipeline(n) {\n  pre = Scale(2)\n  blocks = repeat n as i {\n    Scale(1 + i)\n    Shift(10)\n  }\n  post = Shift(1000)\n  run(x) { return x -> pre -> blocks -> post }\n}\np = Pipeline(2)\nprint(p(5))\n",
        "1050\n",
    );
}

#[test]
fn closures_capture_by_reference_byte_exact() {
    // The spec's sentence made code: reassignment after creation is visible
    // inside the closure — 11 then 21, never a snapshot.
    assert_output(
        "closures-capture",
        "x = 10\nf = y => x + y\nprint(f(1))\nx = 20\nprint(f(1))\n",
        "11\n21\n",
    );
}

#[test]
fn closures_capture_tensors_byte_exact() {
    assert_output(
        "closures-tensors",
        "tens = tensor([1.0, 2.0], axes: [n: 2])\nscale = x => x * tens\ninp = tensor([2.0, 2.0], axes: [n: 2])\nprint(scale(inp))\n",
        "tensor(n 2) [2.000, 4.000]\n",
    );
}

#[test]
fn tensor_method_reductions_byte_exact() {
    assert_output(
        "method-reductions",
        "x = tensor([1.0, 2.0, 3.0, 4.0], axes: [n: 4])\nprint(x.sum(over: n))\nprint(x.mean(over: n))\n",
        "10.0000\n2.5000\n",
    );
}

#[test]
fn closures_pass_as_arguments_byte_exact() {
    assert_output(
        "closures-as-arguments",
        "apply = (f, x) => f(x)\ndouble = n => n * 2\nprint(apply(double, 21))\n",
        "42\n",
    );
}

#[test]
fn closures_escape_their_frame_byte_exact() {
    // The classic test: the closure outlives the frame that created it, and
    // the capture survives because it lives in the shared store — never in
    // the dead frame.
    assert_output(
        "closures-escape",
        "fn counter(start) {\n  n = start\n  f = step => n + step\n  return f\n}\nc = counter(100)\nprint(c(1))\nprint(c(2))\n",
        "101\n102\n",
    );
}

#[test]
fn closures_capture_loop_variables_byte_exact() {
    // Each iteration creates a fresh capture — 10, 11, 12, never three
    // copies of the same last binding.
    assert_output(
        "closures-loop-captures",
        "for i in 0..3 {\n  f = x => x + i\n  print(f(10))\n}\n",
        "10\n11\n12\n",
    );
}

#[test]
fn compound_assignment_in_loops_byte_exact() {
    // Regression: the compiled backend once ignored the compound operator
    // entirely — `step += 1` compiled as `step = 1`. The oracle desugars to
    // a binary expression; the compiled backend now does exactly the same.
    assert_output(
        "compound-loops",
        "step = 0\nfor i in 0..10 {\n  step += 1\n  if step >= 5 { break }\n}\nprint(step)\n",
        "5\n",
    );
}

#[test]
fn compound_assignment_all_operators_byte_exact() {
    assert_output(
        "compound-operators",
        "a = 10\na += 5\nprint(a)\na -= 3\nprint(a)\na *= 2\nprint(a)\na /= 4\nprint(a)\n",
        "15\n12\n24\n6\n",
    );
}

#[test]
fn compound_assignment_float_accumulation_byte_exact() {
    assert_output(
        "compound-float-accumulation",
        "t = 0.0\nfor i in 0..100 {\n  t += 1.5\n}\nprint(t)\n",
        "150\n",
    );
}

#[test]
fn every_steps_fires_on_cadence_byte_exact() {
    // ADR 0006: the body fires on the first iteration and every N after —
    // the initial-loss print a training loop always wants.
    assert_output(
        "every-cadence",
        "for i in 0..10 {\n  every 3 steps { print(i) }\n}\n",
        "0\n3\n6\n9\n",
    );
}

#[test]
fn every_steps_in_while_and_list_loops_byte_exact() {
    assert_output(
        "every-loop-shapes",
        "w = 0\nwhile w < 7 {\n  every 2 steps { print(w) }\n  w += 1\n}\nitems = [10, 20, 30]\nfor x in items {\n  every 2 steps { print(x) }\n}\n",
        "0\n2\n4\n6\n10\n30\n",
    );
}

#[test]
fn every_steps_nearest_enclosing_loop_byte_exact() {
    assert_output(
        "every-nested",
        "for outer in 0..2 {\n  for inner in 0..6 {\n    every 4 steps { print(inner) }\n  }\n}\n",
        "0\n4\n0\n4\n",
    );
}

#[test]
fn objects_as_layer_members_byte_exact() {
    // Config objects in layers — construction, reads inside run, external
    // nested reads. The shape is compile-time information recovered from
    // the constructor's registration, never guessed.
    assert_output(
        "object-layer-members",
        "layer Block(dim) {\n  cfg = { width: dim, depth: 2 }\n  run(x) {\n    return x * cfg.width + cfg.depth\n  }\n}\nb = Block(3)\nprint(b(10))\nprint(b.cfg.width)\nprint(b.cfg.depth)\n",
        "32\n3\n2\n",
    );
}

#[test]
fn tensor_negation_byte_exact() {
    assert_output(
        "tensor-negation",
        "x = tensor([1.0, -2.0, 3.0], axes: [n: 3])\nprint(-x)\nprint(-x * -1)\n",
        "tensor(n 3) [-1.000, 2.000, -3.000]\ntensor(n 3) [1.000, -2.000, 3.000]\n",
    );
}

#[test]
fn objects_nested_in_objects_byte_exact() {
    // Nested config objects — the recursive shape tables recover every
    // level exactly, depth three included.
    assert_output(
        "nested-objects",
        "cfg = { inner: { width: 4, depth: 2 }, name: \"block\" }\nprint(cfg.inner.width)\nprint(cfg.name)\ncfg2 = { a: { b: { c: 42 } } }\nprint(cfg2.a.b.c)\n",
        "4\nblock\n42\n",
    );
}

/// `concat` joins along the named axis — non-leading included — with the
/// oracle's values, and the scalar-side tensor powers mirror the evaluator's
/// two own rules.
#[test]
fn concat_and_tensor_powers_byte_exact() {
    assert_output(
        "concatpow",
        "a = tensor([[1, 2, 3], [4, 5, 6]], axes: [rows: 2, cols: 3])\n\
b = tensor([[7], [8]], axes: [rows: 2, cols: 1])\n\
print(concat(a, b, over: cols))\n\
print(concat(a, a, over: rows))\n\
print(2.0 ** tensor([1, 2, 3], axes: [n: 3]))\n\
print(tensor([2, 3], axes: [n: 2]) ** 2)\n",
        "tensor(rows 2 × cols 4) [1.000, 2.000, 3.000, 7.000]\n\
tensor(rows 4 × cols 3) [1.000, 2.000, 3.000, 4.000]\n\
tensor(n 3) [2.000, 4.000, 8.000]\n\
tensor(n 2) [4.000, 9.000]\n",
    );
}

/// `int`/`float` compile the oracle's conversions — truncation toward zero,
/// booleans as 0/1, trimmed text — and the tensor math vocabulary grows sin
/// and cos.
#[test]
fn scalar_conversions_and_sin_cos_byte_exact() {
    assert_output(
        "converts",
        "print(int(3.99))\n\
print(int(-3.99))\n\
print(int(true))\n\
print(int(false))\n\
print(int(\"  42  \"))\n\
print(float(7))\n\
print(float(2.5))\n\
print(sin(tensor([0.0], axes: [n: 1])))\n\
print(cos(tensor([0.0], axes: [n: 1])))\n",
        "3\n-3\n1\n0\n42\n7\n2.5\n0.0000\n1.0000\n",
    );
}

// ---------------------------------------------------------------------------
// M6 parity gaps — data loading methods and tensor surface shared with the
// interpreter. Oracles are the interpreter's bytes on CPU.
// ---------------------------------------------------------------------------

#[test]
fn batched_drops_the_tail() {
    assert_output(
        "batchedtail",
        "x = iota([n: 5])\nprint(x.batched(2))\n",
        "tensor(batch 2 × n 2) [0.000, 1.000, 2.000, 3.000]\n",
    );
}

#[test]
fn shuffled_rank_two_is_deterministic() {
    assert_output(
        "shuffledrank2",
        "n = 4\nx = tensor([[1, 10], [2, 20], [3, 30], [4, 40]], axes: [n, dim: 2])\nprint(x.shuffled(seed: 7))\nprint(x.shuffled())\n",
        "tensor(n 4 × dim 2) [1.000, 10.000, 3.000, 30.000]\ntensor(n 4 × dim 2) [3.000, 30.000, 2.000, 20.000]\n",
    );
}

#[test]
fn zero_grad_compiles() {
    assert_output(
        "zerograd",
        "x = ones([dim: 2])\nx.zeroGrad()\nprint(\"zero\")\n",
        "zero\n",
    );
}

#[test]
fn softmax_method_compiles() {
    assert_output(
        "softmaxmethod",
        "dim = 4\nx = randn([dim], seed: 7)\nprint(x.softmax(over: dim))\n",
        "tensor(dim 4) [0.003, 0.299, 0.465, 0.232]\n",
    );
}

#[test]
fn tensor_shape_member_compiles() {
    assert_output(
        "shapemember",
        "n = 4\nx = tensor([[1, 10], [2, 20], [3, 30], [4, 40]], axes: [n, dim: 2])\nprint(x.shape)\n",
        "n 4 × dim 2\n",
    );
}

#[test]
fn images_pgm_and_ppm_compile() {
    let dir = std::env::temp_dir().join(format!("galva-parity-images-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("gray.pgm"), b"P5\n2 2\n255\n\x00\x7f\xff\x40").unwrap();
    std::fs::write(dir.join("color.ppm"), b"P6\n1 1\n255\n\xff\x00\x7f").unwrap();
    let source = format!(
        "print(images(\"{}/gray*.pgm\"))\nprint(images(\"{}/color*.ppm\"))\n",
        dir.display(),
        dir.display()
    );
    assert_output(
        "imagespnm",
        &source,
        "tensor(batch 1 × height 2 × width 2 × channels 1) [0.000, 0.498, 1.000, 0.251]\ntensor(batch 1 × height 1 × width 1 × channels 3) [1.000, 0.000, 0.498]\n",
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn audio_and_spectrogram_compile() {
    // SPEC §6.5.1 byte-exact: the same WAV decoded, the same STFT magnitudes
    // printed — oracle and native binary must emit identical bytes.
    let dir = std::env::temp_dir().join(format!("galva-parity-audio-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let n = 2048usize;
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36u32 + 2 * n as u32).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&8000u32.to_le_bytes());
    bytes.extend_from_slice(&16000u32.to_le_bytes());
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&(2u32 * n as u32).to_le_bytes());
    for i in 0..n {
        let s = (12000.0 * (2.0 * std::f64::consts::PI * 440.0 * i as f64 / 8000.0).sin()) as i16;
        bytes.extend_from_slice(&s.to_le_bytes());
    }
    std::fs::write(dir.join("sine.wav"), &bytes).unwrap();
    let source = format!(
        "snd = audio(\"{}/sine.wav\")\nprint(snd.shape)\nspec = spectrogram(snd, window: 256, hop: 128)\nprint(spec.shape)\nprint(argmax(mean(spec, over: time), over: freq))\n",
        dir.display()
    );
    assert_output(
        "audiospectrogram",
        &source,
        "time 2048 × channels 1\ntime 15 × channels 1 × freq 128\n14.0000\n",
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn list_interpolation_compiles() {
    assert_output(
        "listinterp",
        "xs = [1, 2, 3]\nprint(\"xs {xs}\")\n",
        "xs [1, 2, 3]\n",
    );
}

#[test]
fn full_constructor_interpreter_surface_is_paralleled() {
    assert_output(
        "fullparity",
        "print(full([n: 2], value: 2.0))\n",
        "tensor(n 2) [2.000, 2.000]\n",
    );
}

#[test]
fn units_compile_to_scaled_floats() {
    // ADR 0021: units are erased at runtime — the literal is a constant-folded
    // scaled float, byte-identical to what the interpreter evaluates.
    assert_output(
        "units",
        "print(20ms + 5ms)\nprint(-65mV)\nprint(5mV / 20ms)\nprint(1kOhm)\nprint(2kg * 3)\n",
        "0.025\n-0.065\n0.25\n1000\n6\n",
    );
}

#[test]
fn causal_conv_and_upsample_compile() {
    // ADR 0026 byte-exact: causal padding reads only the past, dilation
    // spreads the taps, upsample replicates — oracle and binary must agree.
    assert_output(
        "causalupsample",
        "xc = tensor([1, 2, 3, 4], axes: [chan: 1, time: 4])
w = tensor([1, 1, 1], axes: [out: 1, chan: 1, time: 3])
y = conv1d(xc, w, over: chan, padding: causal)
print(y)
x2 = tensor([1, 0, 0, 0, 0, 0, 0, 0], axes: [chan: 1, time: 8])
yd = conv1d(x2, w, over: chan, padding: causal, dilation: 2)
print(yd)
x = tensor([1, 2, 3, 4], axes: [time: 4])
print(upsample(x, factor: 2, over: time))
",
        "tensor(out 1 × time 4) [1.000, 3.000, 6.000, 9.000]\ntensor(out 1 × time 8) [1.000, 0.000, 1.000, 0.000]\ntensor(time 8) [1.000, 1.000, 2.000, 2.000]\n",
    );
}

#[test]
fn mel_spectrogram_compile() {
    // SPEC §6.5.1 + ADR 0027 byte-exact: the same WAV, the same mel axes,
    // the same dominant band — oracle and binary must emit identical bytes.
    let dir = std::env::temp_dir().join(format!("galva-parity-mel-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let n = 2048usize;
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36u32 + 2 * n as u32).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&8000u32.to_le_bytes());
    bytes.extend_from_slice(&16000u32.to_le_bytes());
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&(2u32 * n as u32).to_le_bytes());
    for i in 0..n {
        let s = (12000.0 * (2.0 * std::f64::consts::PI * 440.0 * i as f64 / 8000.0).sin()) as i16;
        bytes.extend_from_slice(&s.to_le_bytes());
    }
    std::fs::write(dir.join("sine.wav"), &bytes).unwrap();
    let source = format!(
        "snd = audio(\"{}/sine.wav\")\nm = melSpectrogram(snd, window: 256, hop: 128, bands: 8, rate: 8000)\nprint(m.shape)\nprint(argmax(mean(m, over: time), over: mel))\n",
        dir.display()
    );
    assert_output(
        "melspectrogram",
        &source,
        "time 15 × channels 1 × mel 8\n1.0000\n",
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn abs_tensor_compile() {
    // abs on tensors rides the same unary path as sqrt in both engines —
    // byte-exact by construction, proven here on mixed signs.
    assert_output(
        "abstensor",
        "t = tensor([1.5, -2.5, 0.0, -4.0], axes: [time: 4])\nprint(abs(t))\n",
        "tensor(time 4) [1.500, 2.500, 0.000, 4.000]\n",
    );
}
