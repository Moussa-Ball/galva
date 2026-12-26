# ADR 0019 — Standard library resolution: one search, one library

2026-12-26 · decided with Moussa · supersedes nothing, extends SPEC §15

## Context

The rule since the beginning: `use galva.nn` resolves to `std/nn.gva` "walking up
directories from the importing file". In practice this meant the standard library
existed only inside the Galva source tree — a user who writes their first program
anywhere else was told `E0115: there is no standard library here`. The first-contact
experience of the language was a wall. The walk was also implemented in three copies
(checker, interpreter, LLVM backend), which is how the defect survived: each copy
had to be fixed independently and none was.

## Decision

### 1. The search order (SPEC §15)

1. `GALVA_STD` when it names a real directory — explicit intent wins.
2. Walking up from the importing file — a project's own `std/` always wins, so a
   checkout develops the library against its own programs.
3. `<executable>/../share/galva/std` — the installed layout.
4. Walking up from the executable's own directory — development builds and
   side-by-side layouts.

### 2. One program, one library

Module files resolve inside the directory the search found — never by continuing
to walk for a module the first library lacks. The old per-level walk could mix
modules from two different standard libraries into one program; incoherent by
construction, and silent about it.

### 3. One implementation

The search lives in `galva-syntax::resolve` and the checker, the interpreter and
the LLVM backend all call it. A resolution rule written three times is a resolution
rule that will diverge.

## Consequences

- Programs written anywhere resolve the standard library as long as it sits next
  to the executable or in the installed layout — the first-contact wall is gone.
- `GALVA_STD` is the documented override for packaging and testing.
- The odd coherent case the per-level walk served — a project `std/` shadowing
  some modules while borrowing others from the installation — is gone deliberately:
  a project that ships a `std/` ships a whole one.
