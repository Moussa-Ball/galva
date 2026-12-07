//! Fuzz probe: regenerate one fuzzer input by seed, write it to /tmp/fuzz-input.gva,
//! then parse it. Run memory-capped; if it dies, the file holds the culprit.

use galva_syntax::parser::parse_str;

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

fn main() {
    let seed: u64 = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let soup = token_soup(seed, (seed % 40 + 5) as usize);
    std::fs::write("/tmp/fuzz-input.gva", &soup).expect("write probe input");
    let parsed = parse_str(&soup);
    println!("parsed ok, diagnostics: {}", parsed.diagnostics.items.len());
}
