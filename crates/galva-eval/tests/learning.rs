//! The proof that Galva trains: a small network learns XOR end to end,
//! written entirely in the language. Mirrors examples/learn-xor.gva.

use galva_eval::Interpreter;
use galva_syntax::parser::parse_str;

const XOR_PROGRAM: &str = include_str!("../../../examples/learn-xor.gva");

fn loss_of(line: &str) -> f32 {
    // Lines look like `loss at end: 0.0021` — read the number after the colon.
    line.rsplit(':')
        .next()
        .expect("loss line has a colon")
        .trim()
        .parse()
        .expect("loss parses as a number")
}

#[test]
fn a_network_learns_xor() {
    let parsed = parse_str(XOR_PROGRAM);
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
        .run(&parsed.program)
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

/// The convolution slice of M4: examples/learn-conv.gva must train — the loss
/// falls and the kernel moves, through conv1d's forward and backward in the
/// language itself (gradcheck covers the numbers; this covers the wiring).
const CONV_PROGRAM: &str = include_str!("../../../examples/learn-conv.gva");

#[test]
fn a_convolution_learns() {
    let parsed = parse_str(CONV_PROGRAM);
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
        .run(&parsed.program)
        .unwrap_or_else(|e| panic!("the example must run to the end: {}", e.message));

    let before = interp
        .output
        .iter()
        .find(|l| l.starts_with("loss at start"))
        .map(|l| loss_of(l))
        .expect("the example prints the starting loss");
    let after = interp
        .output
        .iter()
        .find(|l| l.starts_with("loss at end"))
        .map(|l| loss_of(l))
        .expect("the example prints the final loss");
    assert!(
        after < before * 0.01,
        "the convolution must learn: start {before}, end {after}"
    );
}

#[test]
fn conv_forward_and_padding_are_exact() {
    // Hand-computed convolutions through the language: valid, same (asymmetric
    // padding included) and strided — the numbers, not just the plumbing.
    let program = r#"
chan = 1
out = 1
height = 3
width = 3
img = tensor([1, 2, 3, 4, 5, 6, 7, 8, 9], axes: [chan, height, width])
k = tensor([1, 0, 0, 1], axes: [out, chan, height: 2, width: 2])
y = conv2d(img, k, over: chan)
print(y)
y2 = conv2d(img, k, over: chan, padding: same)
print(y2.shape)
widthw = 5
x = tensor([1, 2, 3, 4, 5], axes: [chan, widthw])
kw = tensor([1, 0, -1], axes: [out, chan, widthw: 3])
print(conv1d(x, kw, over: chan))
"#;
    let parsed = parse_str(program);
    assert!(!parsed.diagnostics.has_errors());
    let mut interp = Interpreter::new();
    interp
        .run(&parsed.program)
        .unwrap_or_else(|e| panic!("the program runs: {}", e.message));
    let expected = [
        "tensor(out 1 × height 2 × width 2) [6.000, 8.000, 12.000, 14.000]",
        "out 1 × height 3 × width 3",
        "tensor(out 1 × widthw 3) [-2.000, -2.000, -2.000]",
    ];
    assert_eq!(
        interp.output,
        expected.iter().map(|s| s.to_string()).collect::<Vec<_>>()
    );
}

/// The train construct end to end (ADR 0012): examples/train-xor.gva must
/// learn XOR through nested member layers — the recursion, the optimizer
/// object, the rebinding, all of it in the language's own machinery.
const TRAIN_PROGRAM: &str = include_str!("../../../examples/train-xor.gva");

#[test]
fn train_constructs_learns_xor() {
    let parsed = parse_str(TRAIN_PROGRAM);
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
        .run_file(
            &parsed.program,
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../examples/train-xor.gva")
                .as_path(),
        )
        .unwrap_or_else(|e| panic!("train must run to the end: {}", e.message));
    let line = interp
        .output
        .iter()
        .find(|l| l.starts_with("final loss"))
        .expect("the example prints the final loss");
    let loss = loss_of(line);
    assert!(
        loss < 0.01,
        "train must learn XOR — final loss {loss} is not small enough"
    );
}

#[test]
fn rope_rotates_by_position_exactly() {
    // Position 0 is the identity; position 1 rotates the pairs by the angles
    // theta^(−2i/d) — hand-computed values, not just plumbing.
    let program = r#"
tokens = 2
headDim = 4
x = tensor([1, 2, 3, 4, 1, 2, 3, 4], axes: [tokens, headDim])
pos = iota([tokens])
pairIndex = iota([headDim: 2])
theta = 10000
freq = theta ** (pairIndex * (-2.0 / headDim))
angles = pos * freq
cosA = cos(angles)
sinA = sin(angles)
x1 = x.narrow("headDim", 0, 2)
x2 = x.narrow("headDim", 2, 2)
rot1 = x1 * cosA - x2 * sinA
rot2 = x1 * sinA + x2 * cosA
y = concat(rot1, rot2, over: headDim)
row = y.narrow("tokens", 1, 1)
print(row)
"#;
    let parsed = parse_str(program);
    assert!(!parsed.diagnostics.has_errors());
    let mut interp = Interpreter::new();
    interp
        .run(&parsed.program)
        .unwrap_or_else(|e| panic!("rope runs: {}", e.message));
    // Position 1: rot1 = [1·cos(1) − 3·sin(1), 2·cos(.01) − 4·sin(.01)] = [−1.984, 1.960],
    // rot2 = [1·sin(1) + 3·cos(1), 2·sin(.01) + 4·cos(.01)] = [2.462, 4.020] — hand-computed.
    assert_eq!(
        interp.output,
        vec!["tensor(tokens 1 × headDim 4) [-1.984, 1.960, 2.462, 4.020]".to_string()]
    );
}

#[test]
fn the_trainable_tokenizer_roundtrips_a_corpus() {
    // ADR 0013 end to end in the language: train on a corpus, encode text,
    // decode byte-for-byte — and merging actually compresses.
    let dir = std::env::temp_dir().join("galva-tok-test");
    std::fs::create_dir_all(&dir).unwrap();
    let corpus = dir.join("corpus.txt");
    std::fs::write(&corpus, "to be or not to be that is the question").unwrap();
    let program = format!(
        r#"
tok = trainTokenizer("{path}", vocab: 60)
ids = tok.encode("to be or not")
print(ids.shape)
back = tok.decode(ids)
print(back)
stream = tok.encodeFile("{path}")
print(stream.shape)
"#,
        path = corpus.display()
    );
    let parsed = parse_str(&program);
    assert!(!parsed.diagnostics.has_errors());
    let mut interp = Interpreter::new();
    interp
        .run(&parsed.program)
        .unwrap_or_else(|e| panic!("the tokenizer pipeline runs: {}", e.message));
    // "to be or not" is 12 characters; trained merges compress it below that.
    let shape = &interp.output[0];
    let tokens: usize = shape
        .strip_prefix("tokens ")
        .and_then(|rest| rest.parse().ok())
        .expect("the shape line reads as a count");
    assert!(
        tokens < 12,
        "BPE must compress — got {tokens} ids for 12 chars"
    );
    assert_eq!(interp.output[1], "to be or not");
    let _ = std::fs::remove_file(&corpus);
}
