//! Parser fuzzing: random token soups and mutated valid programs must never
//! panic the parser — errors are fine, crashes are not. Required by M1's exit.

use galva_syntax::lexer::lex;
use galva_syntax::parser::parse_str;

/// A small deterministic random source (xorshift) — no external crates.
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
    "20ms",
    "50%",
    "// comment\n",
    "use",
    "kernel",
    "neuron",
    "agent",
];

fn token_soup(seed: u64, len: usize) -> String {
    let mut rng = Rng(seed);
    let mut out = String::new();
    for _ in 0..len {
        out.push_str(FRAGMENTS[rng.below(FRAGMENTS.len() as u64) as usize]);
        out.push(' ');
    }
    out
}

fn random_bytes(seed: u64, len: usize) -> String {
    let mut rng = Rng(seed);
    let mut out = String::new();
    for _ in 0..len {
        let b = (rng.below(95) + 32) as u8;
        out.push(b as char);
    }
    out
}

fn mutate(source: &str, seed: u64) -> String {
    let mut rng = Rng(seed);
    let mut chars: Vec<char> = source.chars().collect();
    if chars.is_empty() {
        return String::new();
    }
    for _ in 0..3 {
        let pos = rng.below(chars.len() as u64) as usize;
        match rng.below(3) {
            0 => {
                chars[pos] = (rng.below(95) + 32) as u8 as char;
            }
            1 => {
                chars.insert(
                    pos,
                    FRAGMENTS[rng.below(FRAGMENTS.len() as u64) as usize]
                        .chars()
                        .next()
                        .unwrap(),
                );
            }
            _ => {
                if chars.len() > 1 {
                    chars.remove(pos);
                }
            }
        }
    }
    chars.into_iter().collect()
}

fn probe_parse(input: &str) {
    std::fs::write("/tmp/galva-fuzz-current.gva", input).expect("write probe");
    let _ = parse_str(input); // must not panic — diagnostics are fine
}

#[test]
fn token_soups_never_panic() {
    for seed in 1..2000u64 {
        let soup = token_soup(seed, (seed % 40 + 5) as usize);
        probe_parse(&soup);
    }
}

#[test]
fn random_bytes_never_panic() {
    for seed in 1..2000u64 {
        let junk = random_bytes(seed, (seed % 60 + 5) as usize);
        probe_parse(&junk);
    }
}

#[test]
fn mutated_examples_never_panic() {
    let sources = [
        include_str!("../../../examples/learn-xor.gva"),
        include_str!("../../../examples/fibonacci.gva"),
        include_str!("../../../examples/learn-mnist.gva"),
    ];
    for source in sources {
        for seed in 1..400u64 {
            let broken = mutate(source, seed * 7919);
            probe_parse(&broken);
        }
    }
}

#[test]
fn lexer_never_panics_on_bytes() {
    for seed in 1..1500u64 {
        let junk = random_bytes(seed * 31, (seed % 80 + 5) as usize);
        std::fs::write("/tmp/galva-fuzz-current.gva", &junk).expect("write probe");
        let _ = lex(&junk);
    }
}
