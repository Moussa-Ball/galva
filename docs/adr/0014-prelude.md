# ADR 0014 — `use galva`: the standard library prelude

## Status

Proposed — closes a hole the aspirational examples opened and the engines
never answered.

## Context

`examples-planned/hello-gpt.gva` — the front page of the site — writes `use galva` bare, and so
does every beginner reaching for the language. Nothing ever defined it: SPEC
§15 specifies `use galva.nn` and no more. The result, found by hand-testing:

- both engines report `there is no module `` — looked for std/.gva` — an
  empty name and an absurd path, against every diagnostic rule of the project;
- the checker, which half-anticipated the question (it looks for
  `std/mod.gva` for the empty tail), resolves the failure *silently* — so
  `galva check` blesses a program both engines refuse: two stories, rule 9.

## Decision

### 1. `use galva` is the whole standard library, written once

`use galva` loads every top-level module of `std/` — exactly as if the user
had written `use galva.nn` then `use galva.optim` then each future module,
in sorted order. It is a documented abbreviation, not magic: the modules are
the same plain-Galva files, loaded by the same machinery, cached the same
way — writing `use galva` and then `use galva.nn` is harmless because a
module evaluates once.

Deriving the prelude from the directory itself means a new standard module
joins it automatically — there is no list in the compiler to forget.

### 2. Missing modules are errors in plain words, everywhere

A module path that resolves to nothing is a diagnostic naming what was
written and where the search walked — in the interpreter, the compiler and
the checker alike. The checker's silent `return` on resolution failure was
a hole: the checker verifies the same program the engines run, or it is not
a checker. No empty names, no `std/.gva`, ever.

## Amendment — the first component is the library's name

Hand-testing after the original decision revealed that resolution silently
discarded the first path component: `use delta.nn` resolved to `std/nn.gva`
exactly like `use galva.nn`. Nothing in the SPEC permitted it; the
implementation simply never looked. Decided: the first component must be
`galva` literally — anything else is an error in plain words in all three
engines. A typo must never be indistinguishable from intent.

## Consequences

- `examples-planned/hello-gpt.gva`'s first line becomes true; the front page keeps its promise.
- The checker gains real module-resolution errors — the wrong-program
  catalogue grows accordingly, per the standing discipline.
- Users' own libraries do not gain re-export machinery in this ADR — the
  prelude is a property of `std/`, not a new module feature. If user
  libraries want aggregation roots later, that is a design of its own.
