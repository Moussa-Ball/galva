//! The `galva` command line tool.
//!
//! Commands today: `check` (parse a file and report problems). Everything else —
//! build, run, serve — lands with its compiler milestone.

use std::process::ExitCode;

use galva_diagnostics::render::{self, ColorChoice};
use galva_syntax::parser::parse_str;

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(command) = args.first() else {
        usage();
        return ExitCode::FAILURE;
    };
    match command.as_str() {
        "check" => check(&args[1..]),
        "fmt" => {
            eprintln!("`galva fmt` arrives with the formatter milestone — not yet available.");
            ExitCode::FAILURE
        }
        "--version" | "-V" | "version" => {
            println!("galva {VERSION}");
            ExitCode::SUCCESS
        }
        "--help" | "-h" | "help" => {
            usage();
            ExitCode::SUCCESS
        }
        other => {
            eprintln!("unknown command `{other}`\n");
            usage();
            ExitCode::FAILURE
        }
    }
}

fn usage() {
    println!(
        "galva {VERSION} — the Galva programming language

USAGE:
    galva <COMMAND>

COMMANDS:
    check <file.gva>   Parse a file and report every problem found
    fmt                Format Galva source (planned)

OPTIONS:
    -h, --help         Show this message
    -V, --version      Show the version"
    );
}

fn check(args: &[String]) -> ExitCode {
    let Some(path) = args.first() else {
        eprintln!("`galva check` needs a file, e.g. `galva check model.gva`");
        return ExitCode::FAILURE;
    };
    let source = match std::fs::read_to_string(path) {
        Ok(source) => source,
        Err(err) => {
            eprintln!("cannot read {path}: {err}");
            return ExitCode::FAILURE;
        }
    };
    let parsed = parse_str(&source);
    if parsed.diagnostics.is_empty() {
        println!("{path}: no problems found");
        return ExitCode::SUCCESS;
    }
    let color = ColorChoice::Auto;
    for diagnostic in &parsed.diagnostics.items {
        let out = render::render(diagnostic, &source, path, color);
        eprintln!("{}", out.text);
    }
    let errors = parsed
        .diagnostics
        .items
        .iter()
        .filter(|d| d.severity == galva_diagnostics::Severity::Error)
        .count();
    let warnings = parsed.diagnostics.items.len() - errors;
    eprintln!(
        "{path}: {errors} error{}, {warnings} warning{}",
        if errors == 1 { "" } else { "s" },
        if warnings == 1 { "" } else { "s" },
    );
    ExitCode::FAILURE
}
