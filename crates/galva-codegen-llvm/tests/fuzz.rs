//! Full-pipeline fuzzing: mutated valid programs must never panic the
//! compiler — parse, check and codegen errors are fine, crashes are not.
//! AGENTS.md §5: a compiler crash on any input is a bug; the fuzzers exist
//! to find them. The parser alone was fuzzed since M1; this target covers
//! the rest of the road a user program travels.

use galva_syntax::parser::parse_str;

/// The same deterministic xorshift source the parser fuzzer uses — a panic
/// found here is reproducible from its seed alone.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

const FRAGMENTS: &[&str] = &[
    "fn",
    "layer",
    "model",
    "if",
    "else",
    "for",
    "in",
    "return",
    "when",
    "every",
    "x",
    "heads",
    "dim",
    "42",
    "3.14",
    "\"text\"",
    "\"interp {x}\"",
    "(",
    ")",
    "[",
    "]",
    "{",
    "}",
    ",",
    ":",
    "=",
    "==",
    "+",
    "-",
    "*",
    "/",
    "->",
    "|",
    ".",
    "..",
    "..=",
    "%",
    "<",
    ">",
    "and",
    "or",
    "not",
    "none",
    "true",
    "false",
    "\n",
    "  ",
    "use",
    "print",
    "tensor",
    "train",
    "backward",
];

fn mutate(source: &str, seed: u64, passes: u64) -> String {
    let mut rng = Rng(seed);
    let mut chars: Vec<char> = source.chars().collect();
    if chars.is_empty() {
        return String::new();
    }
    for _ in 0..passes {
        let pos = rng.below(chars.len() as u64) as usize;
        match rng.below(4) {
            0 => {
                chars[pos] = (rng.below(95) + 32) as u8 as char;
            }
            1 => {
                let frag = FRAGMENTS[rng.below(FRAGMENTS.len() as u64) as usize];
                for (i, c) in frag.chars().enumerate() {
                    chars.insert((pos + i).min(chars.len()), c);
                }
            }
            2 => {
                if chars.len() > 1 {
                    chars.remove(pos);
                }
            }
            _ => {
                // duplicate a slice — valid-structure mutations reach deeper
                let len = rng.below(20) as usize + 1;
                let slice: Vec<char> = chars.iter().skip(pos).take(len).copied().collect();
                let at = rng.below(chars.len() as u64) as usize;
                for (i, c) in slice.into_iter().enumerate() {
                    chars.insert((at + i).min(chars.len()), c);
                }
            }
        }
    }
    chars.into_iter().collect()
}

/// Mirrors the CLI pipeline exactly: parse, stop on errors; check, stop on
/// errors; compile. Any panic anywhere in the chain is a fuzzer failure.
fn probe_pipeline(input: &str) {
    std::fs::write("/tmp/galva-pipefuzz-current.gva", input).expect("write probe");
    let parsed = parse_str(input);
    if parsed.diagnostics.has_errors() {
        return;
    }
    let mut checker = galva_types::Checker::new();
    checker.check_program(&parsed.program);
    let checked = galva_types::dedupe(checker.diagnostics);
    if checked.has_errors() {
        return;
    }
    // Module resolution failure is a normal error here — only panics fail.
    let dir = std::path::Path::new("/tmp");
    let _ = galva_codegen_llvm::compile_to_ir_in(&parsed.program, dir);
}

fn fuzz_corpus(source: &str, seeds: u64, salt: u64) {
    for seed in 1..seeds {
        // Light mutations mostly stay valid — they reach deep into the
        // compiler. Heavier ones explore weirder shapes.
        let passes = 1 + (seed % 3);
        let broken = mutate(source, seed.wrapping_mul(7919).wrapping_add(salt), passes);
        probe_pipeline(&broken);
    }
}

#[test]
fn mutated_scalar_programs_never_panic_the_pipeline() {
    let sources = [
        include_str!("../../../examples/fibonacci.gva"),
        include_str!("../../../examples/fizzbuzz.gva"),
    ];
    for (i, source) in sources.iter().enumerate() {
        fuzz_corpus(source, 1200, i as u64 * 1_000_003);
    }
}

#[test]
fn mutated_tensor_programs_never_panic_the_pipeline() {
    let sources = [
        include_str!("../../../examples/learn-xor.gva"),
        include_str!("../../../examples/learn-linear.gva"),
    ];
    for (i, source) in sources.iter().enumerate() {
        fuzz_corpus(source, 900, 5_000_000 + i as u64 * 1_000_003);
    }
}

#[test]
fn mutated_layer_programs_never_panic_the_pipeline() {
    let sources = [
        include_str!("../../../examples/train-xor.gva"),
        include_str!("../../../examples/mlp-std.gva"),
    ];
    for (i, source) in sources.iter().enumerate() {
        fuzz_corpus(source, 600, 9_000_000 + i as u64 * 1_000_003);
    }
}
