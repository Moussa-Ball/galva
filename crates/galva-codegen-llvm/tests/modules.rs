//! Module semantics in the native compiler: the same rules the reference
//! interpreter enforces, with the same plain-words errors — and never a crash.

/// A circular import is an error in plain words, never a stack overflow
/// (AGENTS.md: a compiler crash on any input is a bug).
#[test]
fn circular_imports_error_instead_of_crashing() {
    let dir = std::env::temp_dir().join(format!("galva-circ-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("a.gva"), "use \"./b.gva\"\nprint(\"a\")\n").unwrap();
    std::fs::write(dir.join("b.gva"), "use \"./a.gva\"\nprint(\"b\")\n").unwrap();

    let source = std::fs::read_to_string(dir.join("a.gva")).unwrap();
    let parsed = galva_syntax::parser::parse_str(&source);
    assert!(!parsed.diagnostics.has_errors());
    let object = dir.join("out.o");
    let result = galva_codegen_llvm::compile_to_object_in(&parsed.program, &object, &dir);

    let _ = std::fs::remove_dir_all(&dir);
    let err = result.expect_err("circular imports are an error, not a crash");
    assert!(
        err.message.contains("circular import"),
        "the error names the cycle in plain words: {err}"
    );
}

fn run_compiled(name: &str, source: &str) -> String {
    let parsed = galva_syntax::parser::parse_str(source);
    assert!(!parsed.diagnostics.has_errors(), "{name}: parses");
    let unique = format!("{}-{}", name, std::process::id());
    let object = std::env::temp_dir().join(format!("galva-test-{unique}.o"));
    let exe = std::env::temp_dir().join(format!("galva-test-{unique}"));
    galva_codegen_llvm::compile_to_object(&parsed.program, &object)
        .unwrap_or_else(|e| panic!("{name}: compiles: {e}"));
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
        })
        .expect("runtime static lib is built with the workspace");
    let link = std::process::Command::new("cc")
        .arg(&object)
        .arg(runtime)
        .args(["-lpthread", "-ldl", "-lm", "-o"])
        .arg(&exe)
        .output()
        .unwrap();
    assert!(
        link.status.success(),
        "{name}: links — {}",
        String::from_utf8_lossy(&link.stderr)
    );
    let run = std::process::Command::new(&exe).output().unwrap();
    let _ = std::fs::remove_file(&object);
    let _ = std::fs::remove_file(&exe);
    assert!(run.status.success(), "{name}: exits cleanly");
    String::from_utf8(run.stdout).unwrap()
}

/// `print` of composites matches the oracle byte-exactly: objects, nested
/// objects, lists — the compiled subset's M5 polish item, closed.
#[test]
fn composite_printing_matches_the_oracle() {
    let src = concat!(
        "p = {name: \"galva\", age: 2, pi: 3.5, ok: true}\n",
        "print(p)\n",
        "outer = {inner: {x: 1, s: \"hi\"}, n: 7, deep: {a: {b: 42}}}\n",
        "print(outer)\n",
        "xs = [1, 2, 3]\n",
        "print(xs)\n",
    );
    assert_eq!(
        run_compiled("composite-print", src),
        "{ name: galva, age: 2, pi: 3.5, ok: true }\n\
         { inner: { x: 1, s: hi }, n: 7, deep: { a: { b: 42 } } }\n\
         [1, 2, 3]\n",
    );
}

/// Layers and closures print the oracle's constants.
#[test]
fn layer_and_closure_printing_matches_the_oracle() {
    let src = concat!(
        "use galva.nn\n",
        "lin = Linear(2, 3, seed: 1)\n",
        "print(lin)\n",
    );
    assert_eq!(run_compiled("layer-print", src), "<layer instance>\n",);
}

/// `len` applies to objects (member count) and text (characters) exactly
/// like the oracle — the M5 polish item, closed.
#[test]
fn len_on_objects_and_text_matches_the_oracle() {
    let src = concat!(
        "p = {name: \"galva\", age: 2, ok: true}\n",
        "print(len(p))\n",
        "xs = [1, 2, 3]\n",
        "print(len(xs))\n",
        "print(len(\"héllo\"))\n",
    );
    assert_eq!(run_compiled("len-object", src), "3\n3\n5\n");
}

/// conv1d/conv2d compile byte-exact with the oracle — forward, stride,
/// padding modes — and gradients flow through the compiled convolution
/// exactly like the interpreter's.
#[test]
fn convolutions_match_the_oracle() {
    let src = concat!(
        "img = tensor([1, 2, 3, 4], axes: [chan: 1, height: 2, width: 2], flow: true)\n",
        "k = tensor([1, 0, 0, 1], axes: [out: 1, chan: 1, height: 2, width: 2], flow: true)\n",
        "y = conv2d(img, k, over: chan)\n",
        "print(y)\n",
        "k2 = tensor([1, 1], axes: [out: 1, chan: 1, height: 1, width: 2])\n",
        "print(conv2d(img, k2, over: chan, padding: same))\n",
        "x = tensor([1, 2, 3, 4, 5], axes: [chan: 1, width: 5])\n",
        "k3 = tensor([1, -1], axes: [out: 1, chan: 1, width: 2])\n",
        "print(conv1d(x, k3, over: chan, stride: 2))\n",
        "print(conv1d(x, k3, over: chan, padding: 1))\n",
        "loss = sum(y, over: [out, height, width])\n",
        "loss.backward()\n",
        "print(img.grad)\n",
    );
    assert_eq!(
        run_compiled("conv-parity", src),
        "5.0000\n\
         tensor(out 1 × height 2 × width 2) [3.000, 2.000, 7.000, 4.000]\n\
         tensor(out 1 × width 2) [-1.000, -1.000]\n\
         tensor(out 1 × width 6) [-1.000, -1.000, -1.000, -1.000]\n\
         tensor(chan 1 × height 2 × width 2) [1.000, 0.000, 0.000, 1.000]\n",
    );
}

/// rope compiles byte-exact — positions, frequencies, the pairing rotation
/// and the final concat all in plain Galva through the compiled subset.
#[test]
fn rope_matches_the_oracle() {
    let src = concat!(
        "use galva.nn\n",
        "x = randn([tokens: 4, headDim: 8], seed: 5)\n",
        "print(rope(x, 4, 8))\n",
        "y = randn([tokens: 2, headDim: 4], seed: 9)\n",
        "print(rope(y, 2, 4, theta: 100))\n",
    );
    assert_eq!(
        run_compiled("rope-parity", src),
        "tensor(tokens 4 × headDim 8) [-2.173, 0.261, 0.551, 0.381]\n\
tensor(tokens 2 × headDim 4) [-5.245, 1.264, 1.446, 0.803]\n",
    );
}
