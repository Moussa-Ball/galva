# 0018 — Learning debugger architecture (M7)

- **Status:** accepted
- **Date:** 2026-12-25

## Context

M7 builds the fourth pillar: debuggable learning. The roadmap scope is
`galva explain`, `watch` sentinels, first-NaN localization in forward and
backward, snapshots and `replay` — terminal views, with the exit criterion
that injected faults (exploding gradients, NaN, dead units, router collapse)
are each detected and reported with the layer, step and source line.

Three properties the project already owns shape everything:

1. **Determinism is proven, not hoped for.** Same seed, same data, same device
   — same bits, verified byte-identical five days apart on real hardware. No
   mainstream framework has this: CUDA training there is nondeterministic by
   default, so a failing run cannot be faithfully re-executed. In Galva it
   can, and that turns the hardest part of a learning debugger — reproducing
   the failure — into a triviality.
2. **Both engines share one tensor implementation.** Instrumentation inside
   `galva-tensor` serves the interpreter and compiled binaries at once.
3. **Every expression carries a span in the interpreter**, and the tape
   already records which op produced every tensor. What is missing is the
   connection between the two: tape nodes know the op, not the source line.

One more honest fact: the interpreter buffers `print` output until the
program ends — and loses it entirely when the program errors. The prints
before a crash never appear. A debugger cannot work on top of that, and the
behavior is wrong on its own terms.

Product decisions taken with Moussa on 2026-12-25: terminal only, no local
web views in this milestone (the roadmap line is updated in the same change);
the debugger targets the interpreter — compiled binaries are documented
honestly as not instrumented in M7; `explain` is first the structural anatomy
of a model; replay is deterministic re-execution.

## Decision

### 1. Provenance: the tape learns where it comes from

In watch mode, every tape node records the source site of the expression
whose evaluation produced it: file, line, column. The mechanism is a
thread-local current-site slot in `galva-tensor`, set by the interpreter
around each tensor-op dispatch and read when a node is created. Nested
internal operations (canonicalization inside a contraction, for instance)
inherit the dispatch-level site, which is the user's mental model: the op
they wrote. Recording costs one branch and two words per node when watch is
on, nothing when off.

Training steps are counted by `backward()` calls — the one boundary every
training loop shares, whether written by hand or produced by `train`. Layer
context is a thread-local stack in the interpreter: entering a layer's `run`
pushes the layer's name, so a report can say which layer was executing.

### 2. Detection: non-finite values are found where they are born

In watch mode, the engine scans every produced tensor for NaN and ±Inf and
reports the first non-finite value with everything the provenance knows:
forward or backward, step count, the operation, the source site, the layer
being run, and the kind of failure (overflow producing Inf, NaN arithmetic,
0/0, log of a non-positive, and so on when the op implies it). The first
non-finite is reported, never a cascade: one root cause in plain words
instead of a thousand downstream NaNs.

The statistics pass the original text imagined here — min, max, zero fraction
on every tensor — was measured and abandoned for the hot path: collecting
statistics doubled the scan's cost, and the sentinels that need them are
later slices. The watch scan detects, nothing else; the error path rescans
to classify, once per run, where cost is invisible. Per-op statistics return
with the sentinels that consume them (slice 7) and the replay dump (slice 8),
scoped to what uses them.

The cost budget is the SPEC's: a few percent, measured — never asserted.
Measurement drove the implementation through three shapes, all reproduced
by `benches/watch-cost.sh` on the hardware of record (tiny-gpt, 200 steps):

1. scan after each op, with statistics: CPU +42% — budget broken;
2. scan after each op, detection only: CPU +23% — still broken;
3. **detection fused into the write loops** (landed): the CPU elementwise
   loops — `binary`, `unary`, and the backward rules — count non-finite
   values in registers as they write, so the scan never re-reads memory.
   A const-generic `SCAN` parameter means `--debug off` does not even
   contain the counting code: the SPEC's `off` costs nothing, literally.

Measured with the fusion in place: **CPU +15%** (2,61 s vs 2,27 s),
**CUDA +163%** (3,08 s vs 1,17 s). The CPU number is the honest state of
slice 3 — above the budget, published rather than hidden, attacked by the
remaining fusion work (reductions, softmax, contractions). The CUDA number
is the transitional host-copy scan exactly as this ADR sequence predicted:
slice 5 replaces it with a device-side reduction fused into the kernels,
which is also what makes the SPEC's few-percent budget reachable on GPU.

Slice 4 (gradient health) added its own cost, measured in the same bench:
CPU watch now totals **+24%** over off. The cause is visible in the open:
norms are computed for every named tensor in the graph, and names stick to
large activation temporaries as much as to parameters. Fusing the norm
accumulation into the gradient write-back (which already copies the data on
CPU) and restricting the check to true parameters is slice-5 consolidation
work — the number is published here so the consolidation can be measured
against it.

### 3. `watch` is the default for training, as the SPEC says

`galva run` executes with watch on. `--debug off` (or `GALVA_DEBUG=off`)
disables instrumentation entirely — no recording, no scans, no cost, the
SPEC's `off` level verbatim. Programs that never call `backward` (no
training) still get forward detection: a NaN in ordinary arithmetic is never
a training-only concern. When measurement of the scan cost is in, the
default is revisited if and only if the measured cost breaks the budget —
and SPEC is updated in the same change, whichever way it goes.

### 4. Reports are sentences, in the terminal, and the program stops

A firing sentinel prints to stderr in the diagnostics style — what fired,
the step, the operation, the source site rendered with the code frame, what
the values looked like — and the run stops there. Continuing past the first
NaN produces only noise; the user who genuinely wants to continue gets the
flag (`--keep-going` is not built until someone needs it — no speculative
surface). Terminal only: no web view exists in this milestone, by Moussa's
decision.

### 5. `replay` is deterministic re-execution

When a sentinel fires, the report ends with the exact command:

```
replay this step: galva debug examples/tiny-gpt.gva
```

`galva debug` re-runs the program with full instrumentation. Because
execution is deterministic, the same fault fires at the same step in the
same operation — there is nothing to capture. At the failing step the
instrumented pass dumps the anatomy of the fault: the producing operation,
its inputs' statistics from the scan pass, the step, the layer, the source
frame. SPEC's "rewind to the last snapshot" language describes the target
optimization — periodic snapshots let the replay start mid-run instead of
from zero — but snapshots change cost, never semantics, so they are future
work documented as such, not a behavior difference.

### 6. `galva explain` is the anatomy of a model

`galva explain file.gva` interprets the program in explain mode: layer and
model construction is recorded, `train` becomes a no-op (data loading runs —
construction must see real shapes), and at the end the anatomy prints: the
layer tree with member names, shapes and per-member parameter counts, totals,
in construction order. That is the structural reading of SPEC §17 — what a
newcomer needs first: how many parameters, where, shaped how. The
step-by-step execution trace the SPEC sentence can also read as is a later
slice, honestly sequenced: it requires a traced forward pass, which is its
own design.

The program's own `print` output is silenced in explain mode — a decision
made at implementation time, when `galva explain examples/train-xor.gva`
printed the training script's own lines above the anatomy. Execution in
explain mode is partial by design (`train` is a no-op), so a print after
`train` would describe a run that did not happen: the "final loss" of an
untrained model is a lie, and a debugging instrument must never tell one.
The anatomy is the output of `galva explain`, whole and clean.

### 7. The higher sentinels are documented heuristics, not magic

- **Exploding gradients**: after each backward, per-leaf gradient norms are
  computed (leaves are few — the cost is small). A sentinel fires when a
  leaf's norm exceeds both an absolute floor and a large multiple of its own
  running median — spikes, not mere largeness, because a healthy large norm
  is not a fault.
- **Dead units**: a `relu` output that is exactly all-zero step after step
  means the units cannot fire again — the gradient there is exactly zero
  forever. The sentinel fires after 10 consecutive all-zero steps, once per
  source site. Implemented as measured, not as first sketched: the evidence
  is read at the step boundary over only the relu and softmax outputs the
  backward pass already collected — never fused into production — so the
  cost is bounded by the few tensors the sentinels are about rather than
  every tensor the model produces.
- **Router collapse**: routing is a softmax whose output concentrates. The
  measured statistic is the mean row sum-of-squares — rows of a softmax sum
  to one, so it runs from 1/E (uniform over E choices) to 1 (one-hot), and
  it is computable in one structure-free pass: the tensor's sum of squares,
  scaled by the row length over the element count. The sentinel fires when
  it saturates at 0.99 for 10 consecutive steps, once per source site. The
  fused cross-entropy produces no softmax tape node, so classifier heads
  never reach this sentinel — only explicit softmaxes do, which is what
  attention and routers are written with.
- Both are warnings, never stops — a statistic is evidence, not certainty,
  and each report discloses its own threshold verbatim. Healthy tiny-gpt
  training is silent on both, verified in the suite.

Each heuristic is written down next to its sentinel with its threshold, and
each threshold is in the report when it fires. No silent numerology.

### 8. Crate layout

`galva-debug` — new crate, depending on `galva-tensor` only: the scan funnels,
statistics, sentinel state machines and report rendering. `galva-tensor`
itself gains only the minimal hooks (the current-site slot, the watch flag,
the production funnel calling into the scan when watch is on), because the
operations live there and cannot depend upward. `galva-eval` wires sites,
layer context, steps and the CLI-facing reports. The dependency direction
stays downward; the layout line in AGENTS.md becomes true in the same change
that creates the crate.

### 9. GPU detection is device-side, asynchronous, and exactly attributed

The transitional host-copy scan (slice 2) paid one synchronization plus one
PCIe crossing per operation — measured at +163% on CUDA, the cost of
serializing a pipeline that exists to be asynchronous. Slice 5 replaces it
with the design the SPEC words name, in two measured phases:

**Phase 1 — the scan moves to the device, the sync moves to the step.**
Every produced tensor is scanned by a small standalone reduction kernel,
launched on the same stream right after its producer: grid-stride,
per-thread counters in registers, one atomic per thread at the end — never
per element, so a fully-NaN tensor costs no serialization. The counters
(three u32: NaN, +inf, -inf) land in a slot in a device-side arena, one slot
per operation in program order. No copy, no sync, no host involvement per
operation — the pipeline never drains for watching. Detection happens at
natural synchronization points, where the engine syncs anyway or amortized
rarely enough not to matter: the end of each backward pass, any tensor copy
to host, the end of the program, and arena wraparound. The drain is one copy
of the used arena region plus one scan of the slots in program order — one
sync per step at most, never one per operation.

The semantics are unchanged and exact: execution order equals launch order
on the single stream, so the earliest non-zero slot in program order is the
operation that created the first non-finite value — the same report, the
same line, the same cause attribution. What changes is only *when* the run
stops: at the end of the step containing the fault rather than in the middle
of it. The ADR honest-words apply: detection is deferred in time, never in
identity. Data-movement ops keep their exemption — they cannot create
non-finite values.

**Phase 2 — fusion into the generated kernels, where measurement justifies.**
The elementwise PTX kernels (unary, binary) are generated in Rust and already
monomorphized per op; generating a watch variant that tests each written
value in registers — a handful of ALU instructions on a memory-bound kernel —
and atomically counting per-slot is the literal reading of the SPEC's "fused
into existing kernels". Whether it beats phase 1's extra kernel launch is a
measurement, not a guess: both are built, the bench decides, the loser is
deleted. cuBLAS contractions cannot be fused — their outputs keep the
standalone scan kernel, which the contraction-heavy workloads amortize.

`--debug off` launches no scan kernels, allocates no arena, records nothing:
off costs nothing on GPU exactly as on CPU.

**What the measurement said, and what it drove (landed).** Phase 1 alone
(scan kernels behind every producer) measured CUDA +36% — inside no budget.
Profiling by elimination then found what the scan kernels were hiding: the
gradient-norm computation of slice 4 copied every named gradient across the
bus each step — dozens of transfers, about 90% of watch's CUDA cost, exposed
once the scan no longer dominated. The consolidation landed in three parts,
each measured by `benches/watch-cost.sh` on the hardware of record:

1. the finite-check fused into the generated elementwise kernels (unary,
   binary) — three predicates per written value, predicated atomics that
   never execute on the happy path — with the scan kernel kept behind cuBLAS
   contractions, softmax, reductions and the backward kernels, which the
   coverage tests proved necessary: the backward CUDA paths constructed
   tensors raw and the scan saw nothing at all;
2. gradient norms reduced where the gradients live — one batched kernel per
   step (a device-side table of pointers, one launch, one copy back)
   replacing dozens of per-gradient host copies, with the f64-atomic
   reordering noise (~1e-16) documented against the sentinel's 100× decision
   ratio;
3. the scan drain wired to the step's natural synchronization points —
   backward end, any tensor copy to host, program end — so the pipeline
   synchronizes once per step at most.

Measured result, same bench, same machine: **CUDA +9,5%** (1,15 s vs 1,05 s)
against the +163% of the transitional scan, **CPU +22%** (2,51 s vs 2,06 s).
The CPU number is the honest residual: the counting fused into the scalar
write loops costs arithmetic in ALU-bound loops, and the per-step norm pass
re-reads every gradient on the host. Whether SIMD-friendly counting or
fusing the norm into the leaf write-back closes it is the next measurement —
the number is published here so that work is measured against it. The CUDA
number stands near the SPEC's few-percent budget; the residual is the scan
kernels behind cuBLAS contractions, which cannot be fused into a library
kernel, published rather than hidden.

Moussa reviewed the measured costs on 2026-12-26 and accepted the milestone
as closed with them: the CPU residual is documented consolidation work, not
a blocker — if it is ever attacked, the published number is what the work is
measured against.

## Alternatives considered

- **Capturing interpreter state for replay** (snapshots of environments,
  closures, tensors): the honest implementation is a deep serialization of
  the entire object graph — weeks of machinery for what determinism gives
  free. Rejected; re-execution is identical bits by proof, not by hope.
- **Opt-in watch** instead of default-on: safer for performance, and wrong
  for the product. The sentinel that is off when you need it saves nothing.
  The SPEC says default, the cost budget is measured, and the measurement —
  not the fear — decides.
- **Detection in the CLI or eval layer** rather than the engine: misses
  everything the engine produces internally (canonicalization intermediates,
  backward temporaries) and serves only one engine. Rejected — detection
  lives where tensors are born.
- **Autopsy-only debugging** (scan the loss each step, bisect after failure):
  cheaper per step and far slower per answer — bisecting a 2000-step run is
  ten runs of guessing. The per-op scan is the direct answer to the direct
  question. Rejected as the primary mechanism.

## Consequences

- SPEC §17 is rewritten in the same change: the debugger levels verbatim, the
  report semantics, `galva debug` as the replay runner, `galva explain` as
  the anatomy, terminal-only.
- ROADMAP M7 gains its slice plan; the "local web views" words leave the
  scope line with the decision recorded — Moussa, 2026-12-25.
- The interpreter's output streams live: `print` writes immediately, and a
  program that errors no longer swallows everything it printed before the
  error. Golden tests compare streams, so their content is unchanged — the
  change is when and whether output appears, not what it says.
- Compiled binaries are not instrumented in M7; the docs say so plainly.
  The engine-level hooks serve them structurally when the time comes.
