//! The `galva` command line tool.
//!
//! Commands: `run` (reference interpreter), `check` (parse + static checking),
//! `fmt` (layout normalization), `build` (native executable via LLVM 18).

use std::process::ExitCode;

mod fmt;

use galva_diagnostics::render::{self, ColorChoice};
use galva_eval::Interpreter;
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
        "run" => run(&args[1..]),
        "debug" => debug(&args[1..]),
        "explain" => explain(&args[1..]),
        "fmt" => format_files(&args[1..]),
        "build" => build(&args[1..]),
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

/// Compile a program in the static integer subset to a native executable:
/// LLVM object emission, then the system linker.
fn build(args: &[String]) -> ExitCode {
    let mut input = None;
    let mut output = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-o" => {
                i += 1;
                output = args.get(i).cloned();
            }
            path if input.is_none() => input = Some(path.to_string()),
            _ => {}
        }
        i += 1;
    }
    let Some(path) = input else {
        eprintln!("`galva build` needs a file, e.g. `galva build main.gva -o main`");
        return ExitCode::FAILURE;
    };
    let source = match std::fs::read_to_string(&path) {
        Ok(source) => source,
        Err(err) => {
            eprintln!("cannot read {path}: {err}");
            return ExitCode::FAILURE;
        }
    };
    let parsed = parse_str(&source);
    let color = ColorChoice::Auto;
    if parsed.diagnostics.has_errors() {
        for diagnostic in &parsed.diagnostics.items {
            let out = render::render(diagnostic, &source, &path, color);
            eprintln!("{}", out.text);
        }
        return ExitCode::FAILURE;
    }
    let base_dir = std::path::Path::new(&path)
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| std::path::PathBuf::from("."));
    let mut checker = galva_types::Checker::new();
    checker.base_dir = Some(base_dir.clone());
    checker.check_program(&parsed.program);
    let checked = galva_types::dedupe(checker.diagnostics);
    if checked.has_errors() {
        for diagnostic in &checked.items {
            let out = render::render(diagnostic, &source, &path, color);
            eprintln!("{}", out.text);
        }
        return ExitCode::FAILURE;
    }
    let object_path = std::env::temp_dir().join(format!(
        "galva-build-{}-{}.o",
        std::process::id(),
        path.replace('/', "_")
    ));
    if let Err(err) =
        galva_codegen_llvm::compile_to_object_in(&parsed.program, &object_path, &base_dir)
    {
        let mut diag = galva_diagnostics::Diagnostic::error(err.to_string()).with_code("E0301");
        if let Some(span) = err.span {
            diag = diag.with_label(galva_diagnostics::Label::primary(span, "here"));
        }
        let out = render::render(&diag, &source, &path, color);
        eprintln!("{}", out.text);
        return ExitCode::FAILURE;
    }
    let exe =
        output.unwrap_or_else(|| path.strip_suffix(".gva").unwrap_or(&path).to_string() + ".out");
    // The tensor runtime is a static library built with the workspace —
    // linking it in makes compiled programs self-contained. It lives next to
    // the galva binary in the target directory.
    // Prefer the release runtime — the kernels inside do the numeric work,
    // and debug kernels are an order of magnitude slower. Fall back to
    // whatever the target directory offers.
    let runtime = std::env::var("GALVA_RUNTIME_NATIVE")
        .map(std::path::PathBuf::from)
        .ok()
        .filter(|p| p.exists())
        .or_else(|| {
            std::env::current_exe().ok().and_then(|exe| {
                exe.parent().and_then(|dir| {
                    let beside = dir.join("libgalva_runtime_native.a");
                    if beside.exists() {
                        return Some(beside);
                    }
                    let target = dir.parent()?.join(if dir.ends_with("debug") {
                        "release"
                    } else {
                        "debug"
                    });
                    let alt = target.join("libgalva_runtime_native.a");
                    alt.exists().then_some(alt)
                })
            })
        });
    let mut command = std::process::Command::new("cc");
    command.arg(&object_path);
    if let Some(runtime) = &runtime {
        command.arg(runtime).arg("-lpthread").arg("-ldl").arg("-lm");
    }
    let link = command.arg("-o").arg(&exe).output();
    let _ = std::fs::remove_file(&object_path);
    match link {
        Ok(result) if result.status.success() => {
            println!("{exe}");
            ExitCode::SUCCESS
        }
        Ok(result) => {
            eprintln!(
                "the linker failed: {}",
                String::from_utf8_lossy(&result.stderr)
            );
            ExitCode::FAILURE
        }
        Err(err) => {
            eprintln!("cannot run the system linker `cc`: {err}");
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
    run <file.gva>     Run a Galva program in the reference interpreter
                       (--device auto|cpu|cuda — explicit selection, wins
                       over everything; default auto: the GPU when one works)
    check <path>…      Parse and statically check files or directories
    fmt <file.gva>…    Format files in place (layout normalization, v1)
    build <file.gva>   Compile to a native executable via LLVM 18
    explain <file.gva> The anatomy of a model: layer tree, shapes, parameter counts
    debug <file.gva>   Replay the run with full instrumentation — the inputs' autopsy at the fault

OPTIONS:
    -h, --help         Show this message
    -V, --version      Show the version"
    );
}

fn format_files(args: &[String]) -> ExitCode {
    if args.is_empty() {
        eprintln!("`galva fmt` needs at least one file, e.g. `galva fmt model.gva`");
        return ExitCode::FAILURE;
    }
    let mut failed = false;
    for path in args {
        let Ok(source) = std::fs::read_to_string(path) else {
            eprintln!("cannot read {path}");
            failed = true;
            continue;
        };
        let formatted = fmt::format(&source);
        if formatted != source {
            if let Err(err) = std::fs::write(path, &formatted) {
                eprintln!("cannot write {path}: {err}");
                failed = true;
                continue;
            }
            println!("{path}: formatted");
        }
    }
    if failed {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

/// The anatomy of a model (ADR 0018 §6): interpret in explain mode —
/// construction runs, `train` is a no-op — and print the layer tree with
/// shapes and parameter counts.
fn explain(args: &[String]) -> ExitCode {
    let mut path = None;
    for arg in args {
        if arg.starts_with('-') {
            eprintln!("unknown option `{arg}` — `galva explain` takes exactly one file");
            return ExitCode::FAILURE;
        }
        if path.is_some() {
            eprintln!("`galva explain` takes exactly one file — more than one file was given");
            return ExitCode::FAILURE;
        }
        path = Some(arg.clone());
    }
    let Some(path) = path else {
        eprintln!("`galva explain` needs a file, e.g. `galva explain model.gva`");
        return ExitCode::FAILURE;
    };
    let source = match std::fs::read_to_string(&path) {
        Ok(source) => source,
        Err(err) => {
            eprintln!("cannot read {path}: {err}");
            return ExitCode::FAILURE;
        }
    };
    let parsed = parse_str(&source);
    let color = ColorChoice::Auto;
    if parsed.diagnostics.has_errors() {
        for diagnostic in &parsed.diagnostics.items {
            let out = render::render(diagnostic, &source, &path, color);
            eprintln!("{}", out.text);
        }
        return ExitCode::FAILURE;
    }
    let mut interpreter = Interpreter::new();
    interpreter.enable_explain_mode();
    if let Err(err) = interpreter.run_file(&parsed.program, std::path::Path::new(&path)) {
        let diagnostic = err.diagnostic().with_code("E0300");
        let out = render::render(&diagnostic, &source, &path, color);
        eprintln!("{}", out.text);
        return ExitCode::FAILURE;
    }
    println!("{}", interpreter.explain_anatomy());
    ExitCode::SUCCESS
}

fn run(args: &[String]) -> ExitCode {
    run_impl(args, false)
}

/// `galva debug` — the replay runner (ADR 0018 slice 8): the same program,
/// re-executed deterministically with full instrumentation. The fault fires
/// again at the same step, and the report grows the inputs' autopsy.
fn debug(args: &[String]) -> ExitCode {
    run_impl(args, true)
}

fn run_impl(args: &[String], replay: bool) -> ExitCode {
    // `--device auto|cpu|cuda` selects where tensors are created for the whole
    // run (SPEC §9). Explicit selection always wins — even explicit `auto`,
    // which must override a broken environment. Without the flag, placement
    // resolves lazily at the first tensor: the environment, then auto. Every
    // other dashed word is a CLI mistake, never a file name to guess at.
    let mut device = None;
    let mut debug = None;
    let mut path = None;
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--device" {
            let Some(value) = args.get(i + 1) else {
                eprintln!("`--device` needs a value: auto, cpu or cuda");
                return ExitCode::FAILURE;
            };
            device = Some(value.as_str());
            i += 2;
        } else if let Some(rest) = args[i].strip_prefix("--device=") {
            device = Some(rest);
            i += 1;
        } else if args[i] == "--debug" {
            let Some(value) = args.get(i + 1) else {
                eprintln!("`--debug` needs a value: off, watch or replay");
                return ExitCode::FAILURE;
            };
            debug = Some(value.as_str());
            i += 2;
        } else if let Some(rest) = args[i].strip_prefix("--debug=") {
            debug = Some(rest);
            i += 1;
        } else if args[i].starts_with('-') {
            eprintln!(
                "unknown option `{}` — `galva run` accepts `--device auto|cpu|cuda`, `--debug off|watch|replay` and one file",
                args[i]
            );
            return ExitCode::FAILURE;
        } else {
            if path.is_some() {
                eprintln!("`galva run` takes exactly one file — more than one file was given");
                return ExitCode::FAILURE;
            }
            path = Some(args[i].clone());
            i += 1;
        }
    }
    let Some(path) = path else {
        eprintln!("`galva run` needs a file, e.g. `galva run hello.gva`");
        return ExitCode::FAILURE;
    };
    match device {
        None => {}
        Some("auto") => galva_tensor::placement::select_auto(),
        Some("cpu") => galva_tensor::placement::select_cpu(),
        Some("cuda") => {
            if let Err(err) = galva_tensor::placement::select_cuda(0) {
                eprintln!("{}", err.0);
                return ExitCode::FAILURE;
            }
        }
        Some(other) => {
            eprintln!("unknown device `{other}` — expected auto, cpu or cuda");
            return ExitCode::FAILURE;
        }
    }
    let source = match std::fs::read_to_string(&path) {
        Ok(source) => source,
        Err(err) => {
            eprintln!("cannot read {path}: {err}");
            return ExitCode::FAILURE;
        }
    };
    let parsed = parse_str(&source);
    let color = ColorChoice::Auto;
    if parsed.diagnostics.has_errors() {
        for diagnostic in &parsed.diagnostics.items {
            let out = render::render(diagnostic, &source, &path, color);
            eprintln!("{}", out.text);
        }
        return ExitCode::FAILURE;
    }
    // Watch is the default for the interpreter (SPEC §17: default for
    // training — the interpreter is where training is debugged). `--debug`
    // wins over `GALVA_DEBUG`; `off` turns the scan off entirely. Compiled
    // binaries carry no debugger in M7 — the docs say so.
    let debug_level = match debug {
        Some(level) => Some(level.to_string()),
        None => std::env::var("GALVA_DEBUG").ok(),
    };
    match debug_level.as_deref() {
        None | Some("watch") => galva_tensor::watch::enable(),
        Some("off") => galva_tensor::watch::disable(),
        Some("replay") => {
            galva_tensor::watch::enable();
            galva_tensor::watch::enable_replay();
        }
        Some(other) => {
            eprintln!("unknown debug level `{other}` — expected off, watch or replay");
            return ExitCode::FAILURE;
        }
    }
    if replay {
        galva_tensor::watch::enable();
        galva_tensor::watch::enable_replay();
    }
    let mut interpreter = Interpreter::new();
    if let Err(err) = interpreter.run_file(&parsed.program, std::path::Path::new(&path)) {
        let diagnostic = err.diagnostic().with_code("E0300");
        let out = render::render(&diagnostic, &source, &path, color);
        eprintln!("{}", out.text);
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

fn check(args: &[String]) -> ExitCode {
    if args.is_empty() {
        eprintln!("`galva check` needs a file or directory, e.g. `galva check model.gva`");
        return ExitCode::FAILURE;
    }
    let mut files = Vec::new();
    for arg in args {
        let p = std::path::Path::new(arg);
        if p.is_dir() {
            let Ok(entries) = std::fs::read_dir(p) else {
                eprintln!("cannot read directory {arg}");
                return ExitCode::FAILURE;
            };
            let mut dir_files: Vec<std::path::PathBuf> = entries
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|path| path.extension().is_some_and(|ext| ext == "gva"))
                .collect();
            dir_files.sort();
            files.extend(dir_files);
        } else {
            files.push(p.to_path_buf());
        }
    }
    if files.is_empty() {
        eprintln!("no `.gva` files found");
        return ExitCode::FAILURE;
    }
    let mut any_failed = false;
    for file in files {
        let path = file.to_string_lossy().into_owned();
        let source = match std::fs::read_to_string(&file) {
            Ok(source) => source,
            Err(err) => {
                eprintln!("cannot read {path}: {err}");
                any_failed = true;
                continue;
            }
        };
        let parsed = parse_str(&source);
        let mut diagnostics = parsed.diagnostics.clone();
        if !parsed.diagnostics.has_errors() {
            let mut checker = galva_types::Checker::new();
            checker.base_dir = file.parent().map(|p| p.to_path_buf());
            checker.check_program(&parsed.program);
            diagnostics = galva_types::dedupe(checker.diagnostics);
        }
        if diagnostics.is_empty() {
            println!("{path}: no problems found");
            continue;
        }
        let color = ColorChoice::Auto;
        for diagnostic in &diagnostics.items {
            let out = render::render(diagnostic, &source, &path, color);
            eprintln!("{}", out.text);
        }
        let errors = diagnostics
            .items
            .iter()
            .filter(|d| d.severity == galva_diagnostics::Severity::Error)
            .count();
        let warnings = diagnostics.items.len() - errors;
        eprintln!(
            "{path}: {errors} error{}, {warnings} warning{}",
            if errors == 1 { "" } else { "s" },
            if warnings == 1 { "" } else { "s" },
        );
        if errors > 0 {
            any_failed = true;
        }
    }
    if any_failed {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}
