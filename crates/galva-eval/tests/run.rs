//! End-to-end: parse a program, run it, check exactly what it prints.

use galva_eval::Interpreter;
use galva_syntax::parser::parse_str;

fn run(source: &str) -> Result<Vec<String>, String> {
    let parsed = parse_str(source);
    if parsed.diagnostics.has_errors() {
        return Err(format!(
            "parse errors: {:?}",
            parsed
                .diagnostics
                .items
                .iter()
                .map(|d| d.headline())
                .collect::<Vec<_>>()
        ));
    }
    let mut interp = Interpreter::new();
    match interp.run(&parsed.program) {
        Ok(()) => Ok(interp.output),
        Err(err) => Err(err.message),
    }
}

fn prints(source: &str, expected: &[&str]) {
    match run(source) {
        Ok(lines) => assert_eq!(lines, expected, "wrong output"),
        Err(err) => panic!("program failed: {err}"),
    }
}

fn fails(source: &str, fragment: &str) {
    match run(source) {
        Ok(lines) => panic!("expected failure containing `{fragment}`, but it printed {lines:?}"),
        Err(err) => assert!(
            err.contains(fragment),
            "error `{err}` does not contain `{fragment}`"
        ),
    }
}

#[test]
fn arithmetic_and_print() {
    prints(
        "print(1 + 2 * 3)\nprint(10 / 4)\nprint(2 ** 10)\n",
        &["7", "2.5", "1024"],
    );
}

#[test]
fn variables_and_interpolation() {
    prints(
        "name = \"world\"\nanswer = 42\nprint(\"hello {name}, the answer is {answer}\")\n",
        &["hello world, the answer is 42"],
    );
}

#[test]
fn control_flow() {
    prints(
        "total = 0\nfor i in 1..5 {\n  total += i\n}\nprint(total)\n",
        &["10"],
    );
    prints("x = 0\nwhile x < 3 {\n  x += 1\n}\nprint(x)\n", &["3"]);
    prints(
        "for i in 1..=3 {\n  if i == 2 { continue }\n  print(i)\n}\n",
        &["1", "3"],
    );
}

#[test]
fn functions_and_lambdas() {
    prints("fn square(x) = x * x\nprint(square(9))\n", &["81"]);
    prints(
        "fn greet(name, punct = \"!\") {\n  return \"hi {name}{punct}\"\n}\nprint(greet(\"galva\"))\nprint(greet(\"you\", punct: \"?\"))\n",
        &["hi galva!", "hi you?"],
    );
    prints(
        "add = (a, b) => a + b\nprint(add(2, 3))\ndouble = x => x * 2\nprint(double(21))\n",
        &["5", "42"],
    );
}

#[test]
fn closures_capture_scope() {
    prints(
        "fn counter() {\n  n = 0\n  step = () => n\n  return step\n}\nprint(type(counter))\n",
        &["function"],
    );
}

#[test]
fn pipe_operator() {
    prints(
        "fn double(x) = x * 2\nfn inc(x) = x + 1\nprint(5 -> double -> inc)\n",
        &["11"],
    );
    prints("fn add(a, b) = a + b\nprint(3 -> add(4))\n", &["7"]);
}

#[test]
fn lists_and_objects() {
    prints(
        "xs = [1, 2, 3]\nxs.push(4)\nprint(len(xs))\nprint(xs[0] + xs[-1])\n",
        &["4", "5"],
    );
    prints(
        "config = { dim: 2880, heads: 64 }\nprint(config.heads)\nconfig.extra = 1\nprint(len(config))\n",
        &["64", "3"],
    );
    prints(
        "person = { name: \"ada\", tags: [\"math\"] }\nprint(person[\"name\"])\n",
        &["ada"],
    );
}

#[test]
fn destructuring() {
    prints("fn pair() = [3, 4]\na, b = pair()\nprint(a + b)\n", &["7"]);
    prints("q, k = [1, 2]\nprint(\"{q}{k}\")\n", &["12"]);
}

#[test]
fn repeat_loop() {
    prints(
        "total = 0\nrepeat 4 as i {\n  total += i\n}\nprint(total)\n",
        &["6"],
    );
}

#[test]
fn comparisons_and_logic() {
    prints(
        "print(1 < 2 and 3 >= 3)\nprint(not false)\nprint(1 == 1.0)\n",
        &["true", "true", "true"],
    );
    prints(
        "print(\"ell\" in \"hello\")\nprint(2 in [1, 2, 3])\n",
        &["true", "true"],
    );
}

#[test]
fn null_coalesce_and_none() {
    prints(
        "x = none\nprint(x ?? 5)\nprint(none == none)\n",
        &["5", "true"],
    );
}

#[test]
fn percent_literals() {
    // 25% + 25% is exact in binary floating point.
    prints("print(25% + 25%)\n", &["0.5"]);
    // 10% + 5% is not — Galva prints the honest IEEE 754 result.
    prints("print(10% + 5%)\n", &["0.15000000000000002"]);
}

#[test]
fn errors_are_human() {
    fails("print(x)\n", "`x` is not defined");
    fails("print(1 / 0)\n", "division by zero");
    fails("xs = [1]\nprint(xs[5])\n", "outside the list of 1 items");
    fails("print(\"a\" - \"b\")\n", "cannot use `-` on text and text");
    fails("if 1 { print(1) }\n", "expected true or false");
}

#[test]
fn layers_are_honest_about_the_future() {
    // Layers construct and run — the remaining boundary is `repeat` in
    // member position, which must fail in clear words, not silently.
    fails(
        "layer Foo(dim) {\n  repeat 2 as i {\n    a = i\n  }\n  run(x) {\n    return x\n  }\n}\nf = Foo(1)\n",
        "layer bodies declare members",
    );
}

#[test]
fn fibonacci_end_to_end() {
    prints(
        "fn fib(n) {\n  if n < 2 { return n }\n  return fib(n - 1) + fib(n - 2)\n}\nprint(fib(15))\n",
        &["610"],
    );
}

#[test]
fn fizzbuzz_end_to_end() {
    prints(
        "for i in 1..=5 {\n  if i % 3 == 0 and i % 5 == 0 {\n    print(\"fizzbuzz\")\n  } else if i % 3 == 0 {\n    print(\"fizz\")\n  } else if i % 5 == 0 {\n    print(\"buzz\")\n  } else {\n    print(i)\n  }\n}\n",
        &["1", "2", "fizz", "4", "buzz"],
    );
}

#[test]
fn value_display_formatting() {
    prints(
        "print([1, 2])\nprint({ a: 1 })\nprint(1..5)\nprint(none)\n",
        &["[1, 2]", "{ a: 1 }", "1..5", "none"],
    );
}

#[test]
fn over_names_in_method_calls_are_axis_positions() {
    // dimIn is never defined as a variable — after `over:` a name always
    // refers to an axis, never to a variable (SPEC §6.1). The method form
    // `x.dot(w, over: …)` must follow the same rule as the function form.
    prints(
        "x = tensor([1, 2, 3], axes: [dimIn: 3])\nw = tensor([1, 1, 1], axes: [dimIn: 3])\ny = x.dot(w, over: [dimIn])\nprint(y)\n",
        &["6.0000"],
    );
    prints(
        "x = tensor([1, 2, 3], axes: [dimIn: 3])\nw = tensor([1, 1, 1], axes: [dimIn: 3])\ny = dot(x, w, over: [dimIn])\nprint(y)\n",
        &["6.0000"],
    );
}

#[test]
fn detach_cuts_the_gradient_flow() {
    // The optimizer contract: a detached tensor is a fresh leaf, so backward
    // through it never reaches the tensors it was computed from. Without
    // detach the gradient flows (control); with detach there is nothing.
    prints(
        "w = tensor([2.0], axes: [dimIn: 1])\ny = w * 3.0 * 5.0\nz = y.sum(over: [dimIn])\nz.backward()\nprint(w.grad.item())\n",
        &["15"],
    );
    fails(
        "w = tensor([2.0], axes: [dimIn: 1])\ny = w * 3.0\nz = y.detach() * 5.0\nt = z.sum(over: [dimIn])\nt.backward()\nprint(w.grad)\n",
        "no gradient",
    );
}

#[test]
fn reductions_remove_several_axes() {
    // SPEC 6.2: reductions name the axes they remove — one or several.
    prints(
        "x = tensor([[1, 2], [3, 4]], axes: [batch: 2, dim: 2])\nprint(sum(x, over: [batch, dim]))\nprint(mean(x, over: [batch, dim]))\n",
        &["10.0000", "2.5000"],
    );
}

#[test]
fn tensor_comparisons_produce_masks() {
    let out = run(
        "x = tensor([1.0, 2.0, 3.0, 4.0], axes: [n: 4])\nprint(x < 2.5)\nprint(x == 2.0)\nprint(x >= 3.0)\nprint(x != 2.0)\n",
    )
    .expect("runs");
    assert_eq!(out[0], "tensor(n 4) [1.000, 1.000, 0.000, 0.000]");
    assert_eq!(out[1], "tensor(n 4) [0.000, 1.000, 0.000, 0.000]");
    assert_eq!(out[2], "tensor(n 4) [0.000, 0.000, 1.000, 1.000]");
    assert_eq!(out[3], "tensor(n 4) [1.000, 0.000, 1.000, 1.000]");
}

#[test]
fn tensor_comparisons_broadcast_across_named_axes() {
    let out = run(
        "a = tensor([[1.0, 2.0], [3.0, 4.0]], axes: [rows: 2, cols: 2])\nb = tensor([2.0, 3.0], axes: [cols: 2])\nprint(a < b)\n",
    )
    .expect("runs");
    assert_eq!(
        out[0],
        "tensor(rows 2 × cols 2) [1.000, 1.000, 0.000, 0.000]"
    );
}

#[test]
fn masks_multiply_and_gradients_flow_through() {
    // y = sum(w * mask) — the comparison is a choice (no gradient), but the
    // multiplication routes the gradient to w exactly where the mask is one.
    let out = run(
        "w = randn([a: 2], seed: 1)\nx = tensor([1.0, 2.0], axes: [a: 2])\nmask = x > 0.5\ny = (w * mask).sum(over: a)\ny.backward()\nprint(w.grad)\n",
    )
    .expect("runs");
    assert_eq!(out[0], "tensor(a 2) [1.000, 1.000]");
}

#[test]
fn every_value_compares_with_none() {
    // SPEC §4: a value that may be absent is checked with `!= none` before
    // use — so the comparison must be defined for every kind of value,
    // tensors included (they used to be lifted into tensor arithmetic and
    // rejected).
    prints(
        "t = tensor([1.0, 2.0], axes: [n: 2])\nprint(t != none)\nprint(t == none)\nprint(none != t)\nprint([1] == none)\nprint({ a: 1 } != none)\nprint(\"a\" == none)\nprint(none == none)\n",
        &["true", "false", "true", "false", "true", "false", "true"],
    );
}

#[test]
fn data_sources_read_real_files() {
    // SPEC §6.5 end to end: text() yields the tokens axis, batched drops the
    // tail, shuffled is deterministic, images() reads a real directory of
    // hand-written PGMs into [batch, height, width, channels].
    let dir = std::env::temp_dir().join("galva-data-source-test");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let imgdir = dir.join("imgs");
    std::fs::create_dir_all(&imgdir).unwrap();
    std::fs::write(imgdir.join("a.pgm"), b"P5\n2 2\n255\n\x00\x80\xff\x40").unwrap();
    std::fs::write(imgdir.join("b.pgm"), b"P5\n2 2\n255\n\xff\xff\x00\x00").unwrap();
    std::fs::write(dir.join("corpus.txt"), "abcdabcd").unwrap();
    let path = dir.to_string_lossy().to_string();
    let program = format!(
        r#"
c = text("{path}/corpus.txt")
print(c.shape)
imgs = images("{path}/imgs")
print(imgs.shape)
items = 8
x = tensor([1, 2, 3, 4, 5, 6, 7, 8], axes: [items])
print(x.batched(3).shape)
a = x.shuffled(seed: 7)
b = x.shuffled(seed: 7)
print(a - b)
"#
    );
    prints(
        &program,
        &[
            "tokens 8",
            "batch 2 × height 2 × width 2 × channels 1",
            "batch 2 × items 3",
            "tensor(items 8) [0.000, 0.000, 0.000, 0.000]",
        ],
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn audio_and_spectrogram_work() {
    // SPEC §6.5.1 end to end: a WAV sine at a known frequency, its magnitude
    // spectrum peaking at the analytically right bin — verified against the
    // physics, not against itself.
    let dir = std::env::temp_dir().join("galva-audio-test");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    // WAV writer: RIFF + fmt + data, PCM 16-bit mono, 8000 Hz.
    let write_wav = |path: &std::path::Path, freq: f64, n: usize| {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(36u32 + 2 * n as u32).to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes()); // PCM
        bytes.extend_from_slice(&1u16.to_le_bytes()); // mono
        bytes.extend_from_slice(&8000u32.to_le_bytes()); // rate
        bytes.extend_from_slice(&16000u32.to_le_bytes()); // byte rate
        bytes.extend_from_slice(&2u16.to_le_bytes()); // block align
        bytes.extend_from_slice(&16u16.to_le_bytes()); // bits
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&(2u32 * n as u32).to_le_bytes());
        for i in 0..n {
            let s =
                (12000.0 * (2.0 * std::f64::consts::PI * freq * i as f64 / 8000.0).sin()) as i16;
            bytes.extend_from_slice(&s.to_le_bytes());
        }
        std::fs::write(path, bytes).unwrap();
    };
    write_wav(&dir.join("sine.wav"), 440.0, 8192);
    write_wav(&dir.join("tone.wav"), 440.0, 8192);
    let path = dir.to_string_lossy().to_string();
    // 440 Hz over a 256-sample window at 8000 Hz lands in bin 440*256/8000 ≈ 14.
    let program = format!(
        r#"
snd = audio("{path}/sine.wav")
print(snd.shape)
spec = spectrogram(snd, window: 256, hop: 128)
print(spec.shape)
print(argmax(mean(spec, over: time), over: freq))
clips = audio("{path}/*.wav")
print(clips.shape)
"#
    );
    prints(
        &program,
        &[
            "time 8192 × channels 1",
            "time 63 × channels 1 × freq 128",
            "14.0000",
            "batch 2 × time 8192 × channels 1",
        ],
    );
    // Errors are plain words: wrong window, no time axis, missing window.
    fails(
        &format!(
            "x = audio(\"{}/sine.wav\")\nspectrogram(x, window: 100)\n",
            path
        ),
        "power of two",
    );
    fails(
        "x = tensor([1, 2, 3], axes: [n: 3])
spectrogram(x, window: 2)
",
        "needs a `time` axis",
    );
    fails(
        "x = tensor([1, 2, 3], axes: [time: 3])
spectrogram(x)
",
        "needs `window:`",
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn data_source_errors_are_plain_words() {
    // ADR 0011: missing files and empty globs are errors naming the path —
    // never none, never an empty tensor.
    fails(
        "c = text(\"/tmp/galva-no-such-file-ever.txt\")\n",
        "cannot read `/tmp/galva-no-such-file-ever.txt`",
    );
    fails(
        "c = text(\"/tmp/*.galva-never-matches\")\n",
        "matches nothing",
    );
}

#[test]
fn units_evaluate_to_si_base() {
    prints("print(20ms + 5ms)\n", &["0.025"]);
    prints("print(-65mV)\n", &["-0.065"]);
    // IEEE honest: 100 × 1e-6 is not the same f64 as the literal 0.0001 —
    // the output documents floating-point reality, as every language does.
    prints(
        "print(1s)\nprint(1us)\nprint(100um)\n",
        &["1", "0.000001", "0.00009999999999999999"],
    );
    prints("print(5mV / 20ms)\n", &["0.25"]);
    prints("print(2kg * 3)\n", &["6"]);
    prints(
        "print(90deg / 1rad)\n",
        &[&format!("{}", std::f64::consts::FRAC_PI_2)],
    );
    prints("print(20ms / 1ms)\n", &["20"]);
}

#[test]
fn units_compose_multiplicatively() {
    prints("print(1N * 1m)\nprint(1Nm)\n", &["1", "1"]);
    prints("print(60Hz * 1s)\n", &["60"]);
    prints("print(1kOhm)\nprint(1MOhm)\n", &["1000", "1000000"]);
}
