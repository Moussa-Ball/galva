# 0001 — Syntax foundations

- **Status:** accepted
- **Date:** 2026-12-07

## Context

Galva targets developers coming from the web (JavaScript, PHP) as well as machine-learning
experts. Existing frameworks are hard to read mainly because of positional tensor
manipulation (`view`, `permute`, negative axes, index slicing) and object-oriented plumbing
(`self`, constructors, device arguments).

## Decision

- Familiar surface (braces, dot calls, `//` comments, objects) with a distinct and simpler
  grammar: no `this`, no `new`, no semicolons, no `undefined`, a single assignment form
  `name = value`, words for logic (`and`, `or`, `not`).
- Three core rules (SPEC §2): axes named after the value giving their size, `->` data flow,
  objects filling parameters by name.
- Dedicated declarations for AI concepts: `layer`, `model`, `neuron`, `network`, `agent`,
  `kernel`, with `run` as the computation block.
- Physical units in the type system.

## Alternatives considered

- **Copy JavaScript/TypeScript syntax**: familiar, but imports its traps (`this`, coercion,
  `let`/`const`/`var`, ASI) and offers nothing for tensors.
- **Python-like indentation syntax**: readable, but less familiar to the target audience and
  fragile for copy-pasted code.
- **Positional shapes with optional names**: two ways to do one thing; positional code remains
  the common case and keeps the readability problem.

## Consequences

- The type checker must implement name-based axis alignment and unit analysis from the start.
- Documentation must teach the three rules early; diagnostics must speak in axis names.
