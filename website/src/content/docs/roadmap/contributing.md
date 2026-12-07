---
title: Contributing
description: How to contribute to Galva — start with the specification, the tests, or the website.
---

Galva is open source under Apache-2.0 OR MIT and welcomes contributions. The project is young, so the most valuable contributions right now are the deep ones:

- **The specification** — open questions are listed in `SPEC.md`. A well-argued design discussion moves the language forward more than code at this stage.
- **Tests and examples** — every behavior of the lexer and parser is pinned by tests; more adversarial inputs are always welcome.
- **The compiler itself** — name resolution and type checking (M2) is the next milestone.

## Ground rules

Everything is in the repository's `AGENTS.md` — read it first; humans and coding agents follow the same rules. The short version:

- English only, everywhere in the repository.
- Facts only — never claim a feature works when it does not.
- The specification leads, the implementation follows.
- Small, verified steps: tests and docs travel with the code.

## The workflow

1. Open an issue describing what you want to change and why.
2. For design changes, write or extend an ADR in `docs/adr/`.
3. Implement with tests; `cargo fmt`, `cargo clippy` and `cargo test` must be clean.
4. Update the documentation and the website in the same change — in English *and* French.
