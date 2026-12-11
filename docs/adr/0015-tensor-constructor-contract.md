# ADR 0015 — the tensor constructor's contract

## Status

Proposed — repairs a rule-4 violation and a two-stories divergence found by
hand-testing.

## Context

`tensor(values, axes: …)` existed in both engines for months without a word
in SPEC — a rule-4 violation predating the discipline. Hand-testing then
showed the engines disagreed on it: the interpreter accepted positional
axes (`tensor(data, [rows, cols])`) while the native compiler rejected them,
and the compiler's rejections were bare strings — no location, no why, no
fix — against every diagnostics rule. The checker blessed all of it.

## Decision

1. **The contract is specified** (SPEC §6): one positional data argument,
   a named `axes:` list literal, entries labeled (`[n: 3]`) or bare
   identifiers (`[batch, dim]`). Nothing else was ever used in the
   repository — every example writes the named form.
2. **Arguments are named, applied.** Positional axes are an error in both
   engines — SPEC §1 already said so for everything; the constructor was
   simply never aligned. The interpreter tightened to the compiler, never
   the reverse: permissiveness is the worst interface to keep.
3. **Statically certain violations are the checker's** — E0116, in the full
   diagnostic format, at `galva check` time. The boundary is the checker's
   law, measured against the engines: extra positional arguments are
   tolerated by both engines, so the checker stays silent there; missing
   data, missing `axes:`, a non-literal `axes:` or a malformed entry are
   rejected by both engines, so the checker rejects them statically.

## Consequences

- `galva check`, `galva run` and `galva build` tell one story about the
  constructor — verified end to end and catalogued in
  `tests/wrong/tensor-missing-axes.gva` and `tensor-malformed-axis.gva`.
- Honestly out of scope, the wider class the same hand-testing surfaced:
  arithmetic on wrong operand types (`[1,2] * 3`) is still a runtime error
  the checker cannot see — in both engines consistently, at least. Static
  operand checking is checker-coverage work, not module-seam work.
