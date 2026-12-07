# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project
uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `galva run` — the reference interpreter executes the scalar subset of the language:
  numbers, text, booleans, lists, objects, functions, closures, pipes, destructuring
  and control flow, with human-readable runtime errors. Domain constructs (`layer`,
  `kernel`, units, …) fail with honest "not yet" messages.
- `galva fmt` — layout normalization driven by lexer tokens: two-space indentation,
  trailing whitespace and blank runs, exact final newline. v1 does not rewrite expressions.
- Examples `fizzbuzz.gva` and `fibonacci.gva`, which run today.
- The website: landing page and documentation in English and French (Astro + Starlight),
  machine-readable status at `/status.json`.
- `galva check` — parses a file and reports every problem, rendered in the style of
  SPEC §16 with colors, underlines and fixes.
- The compiler front end: `galva-diagnostics` (spans, codes, rendering) and
  `galva-syntax` (lexer and parser for the full grammar, with error recovery).
- Examples covering the design: `hello`, `gpt-oss`, `train-loop`, `neurons`,
  `agent-arm`, `kernel-norm`, `vision`, `fine-tune` — all enforced to parse by tests.
- Language specification draft v0.1 (`SPEC.md`).
- Project operating manual for contributors and coding agents (`AGENTS.md`).
- Roadmap with milestones M0–M11 (`ROADMAP.md`).
- Repository infrastructure: pinned toolchain, `cargo deny`, dual license, CI running
  fmt, clippy, tests, deny and the website build.
