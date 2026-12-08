# 0002 — Native compiler pipeline (M5)

- **Status:** accepted
- **Date:** 2026-12-07

## Context

The reference interpreter spends nearly all of its time outside the real arithmetic:
a tiny-gpt step is ~0.36 s of which the raw math is a few percent. M5 exists to remove
that overhead by compiling Galva to native code. Constraints: the interpreter remains
the correctness oracle forever (AGENTS.md §5), LLVM 18 is installed on the dev machine,
memory is limited (15 GB), and the work must land in verifiable slices — no big-bang
compiler rewrite.

Unknowns that shape the architecture, honestly stated: we do not yet know how the
interpreter's time splits between AST walking/dispatch, per-op allocation and index
arithmetic inside the tensor ops themselves. Profiling comes before commitments.

## Decision

1. **Measure first.** Before writing codegen, profile tiny-gpt in the interpreter and
   record where the time goes (dispatch, allocation, op kernels, autodiff bookkeeping).
   The result decides what the compiler must generate and is published in the ADR
   appendix or the milestone notes.

2. **Pipeline shape:** AST → tensor IR (`galva-ir`) → optimization passes (`galva-opt`,
   starting with elementwise fusion) → LLVM (`galva-codegen-llvm` through `inkwell`,
   system LLVM 18). The IR is deliberately minimal at first — a straight-line graph of
   shape-specialized tensor operations — and grows only when a pass needs more.

3. **Whole-program compilation of a static subset, not a hybrid.** The first compiled
   programs are those tiny-gpt belongs to: statically known shapes, loops, lists,
   tensor math, scalar control flow. Dynamic features (closing over mutable state,
   reflection-like uses) are out of scope until the IR matures; the compiler says no
   in plain words rather than guessing.

4. **Parity is the definition of correct.** Every compiled program is diffed against
   the interpreter bit-for-bit-except-float-tolerance in CI, on the same seeds.
   `galva build` is the deliverable; `galva run` keeps using the interpreter.

5. **inkwell pinned to the system LLVM** (feature `llvm18`), version recorded in
   `crates/galva-codegen-llvm/Cargo.toml` with the usual 7-day-minimum rule.

## Alternatives considered

- **Cranelift instead of LLVM**: pure Rust, lighter builds, but weaker optimization and
  AGENTS.md already fixes LLVM; the system has LLVM 18 installed, so the heavy cost of
  LLVM (building it) does not apply here.
- **Hybrid: compile hot tensor regions, interpret the rest**: smaller first step, but the
  boundary marshalling (values crossing interpreter/native per call) eats much of the win
  and complicates autodiff, which must see whole graphs to fuse.
- **Skip the IR, AST → LLVM directly**: faster to first light, but fusion and memory
  planning would have no home, and M6 (CUDA) would reimplement the analysis — the IR is
  the shared contract for all backends.
- **Optimize the interpreter instead**: cheaper, but its ceiling is the dispatch and
  allocation model itself; even a perfect interpreter does not fuse loops or remove
  temporary materialization.

## Consequences

- New crates `galva-ir`, `galva-opt`, `galva-codegen-llvm` enter the workspace in the
  dependency order fixed by AGENTS.md §3.
- The IR's op set mirrors `galva-tensor` semantics exactly; any divergence is a bug
  caught by parity tests.
- `galva build` gains a clear error for programs outside the static subset — the error
  catalog grows and is snapshot-tested like everything else.
- Benchmarks land in `benches/` before any performance claim is published anywhere.

## Appendix — the measurement (2026-12-07, same day, before any codegen)

Instrumented run of tiny-gpt (`GALVA_PROFILE=1`, 100 steps + generation,
release build, dev machine). Timers nest, so the backward figure is part of
the tensor figure; the subtraction gives the split:

```
backward (autodiff walk + rules):  74.8% of total time
forward tensor ops:                17.6%
interpreter dispatch — everything:  7.6%
```

Consequences this measurement imposes:

1. **Compiling away interpretation buys ~8%, not 100×.** The language-level
   dispatch is nearly free already. Any M5 plan sold on "removing interpretation
   overhead" is dishonest — the overhead is in the kernels and the autodiff
   bookkeeping.
2. **The backward pass is the whale** at three quarters of the time. Its rules are
   compositions of generic forward ops (`mul`, `unbroadcast`, `arrange`, …), each
   materializing full copies per node of the graph; accumulation allocates a fresh
   tensor per contribution, and stored gradients are copied again at the end.
   Realistic upside lives here.
3. **The compiler's value is fusion and memory planning, not codegen per se** —
   exactly the work that has no meaning without the IR (decision 2), which is why
   the IR-first pipeline survives the measurement. Elementwise chains in backward
   rules are the first fusion target.
4. **Cheap preliminary wins exist in `galva-tensor` itself** (in-place accumulation,
   fewer copies in `unbroadcast`/`arrange`) and benefit both the interpreter and the
   compiled kernels, since early codegen will reuse the same op implementations as
   building blocks. They do not replace the compiler — copies eliminated once are
   still separate kernel launches the compiler can fuse away entirely.
5. `GALVA_PROFILE=1` stays in the tree as the standing measurement tool; every M5
   optimization claim is measured against it and against `benches/` end-to-end times.


## Addendum — slice 1 facts (first `galva build` landing)

The end-to-end pipeline now exists and is proven on the static scalar subset:
parse → LLVM IR (inkwell 0.5, LLVM 18 dynamically linked against the system
library) → object file → system linker → native executable. Facts measured:

- fib(35) recursive: interpreter ~18.0 s, native ~0.05 s, byte-identical
  output. ~350× on scalar recursion — consistent with consequence 1 above,
  since scalar code is nearly pure dispatch in the interpreter. This does NOT
  transfer to tensor workloads: there the kernels dominate, which is why the
  tensor slices aim at fusion rather than dispatch removal.
- The interpreter's strict semantics are mirrored exactly in compiled code:
  `if` requires a real boolean ("does not guess truthiness"), comparisons
  produce booleans printed as `true`/`false`, division/modulo follow Rust's
  sign rules. Parity is enforced by 14 tests compiling, linking, executing
  and diffing against oracles.
- `inkwell` feasibility on the dev machine required `prefer-dynamic` — the
  distribution's static LLVM archive is unusable (`libPolly` missing), the
  shared `libLLVM-18.so` works. Pinned in `crates/galva-codegen-llvm/Cargo.toml`.
- LLVM's own verifier runs on every module before emission: invalid IR is a
  compile error in plain words, never a compiled-program crash. (The first
  fibonacci build segfaulted on a double terminator; the verifier now catches
  that class of bug at compile time.)
