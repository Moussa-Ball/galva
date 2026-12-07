//! The proof that Galva trains: a small network learns XOR end to end,
//! written entirely in the language. Mirrors examples/learn-xor.gva.

use galva_eval::Interpreter;
use galva_syntax::parser::parse_str;

const XOR_PROGRAM: &str = include_str!("../../../examples/learn-xor.gva");

fn loss_of(line: &str) -> f32 {
    // Lines look like `loss at end: tensor(scalar) [0.002]` — read the number.
    let start = line.find('[').expect("loss line has a preview") + 1;
    let end = line.find(']').expect("loss line has a preview");
    line[start..end].parse().expect("loss parses as a number")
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
