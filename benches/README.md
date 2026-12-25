# Benchmarks

Every performance claim in this repository must be reproducible: hardware,
versions and command written next to the number (AGENTS.md §2).

## `kernel-times.sh` — the standing interpreter/kernel measurement

Measures wall time of a fixed tiny-gpt workload (200 training steps + 20
generation steps, so the run fits in seconds) plus the `GALVA_PROFILE=1`
forward/backward/dispatch split. Run it before and after any kernel or
compiler change; record both numbers in the commit message or changelog.

```bash
bash benches/kernel-times.sh
```

Hardware of record for the numbers published so far: the dev machine in
AGENTS.md §11 (Linux, GTX 1650 — though this workload is pure CPU), rustc
pinned in `rust-toolchain.toml`, `--release` build.

## `device-times.sh` — CPU vs CUDA on the fixed tiny-gpt workload (M6)

```bash
bash benches/device-times.sh
```

Measured on the dev machine of record (GTX 1650, driver 595.112.07, CUDA 12.0
toolchain), release build, 200-step workload — the M6 crossover evidence:

| device | wall (best of 2) |
|---|---|
| cpu | 2.14 s |
| cuda | 1.41 s |

CUDA is 1.5x faster at tiny-gpt's size after the cuBLAS handle caching fix
(before it: 2x slower — the handle was created per contraction, ~230 us of
heuristics against microseconds of math). The remaining runtime is dominated
by kernel-launch count, not arithmetic; see ROADMAP M6 slice 7. Post-fusion
numbers below — run the harness, do not trust this table over it.

## `adam-fusion.sh` — the fused optimizer A/B (M6 slice 7)

```bash
bash benches/adam-fusion.sh
```

The fused Adam primitive measured the honest way: one interpreter binary, one
session, two tiny-gpt twins differing only in the optimizer call — std adam()
(fused) against the composition written out by hand (unfused), alternating
runs, best of 3 each. Bit check first: identical losses (step 100: 2.6276 both
arms — the byte-exactness proofs live in `galva-tensor/tests/adam.rs`).

| device | unfused best | fused best | result |
|---|---|---|---|
| cpu | 2.25 s | 2.22 s | **wash** — same arithmetic, memory-bound either way |
| cuda | 1.31 s | 1.04 s | **fusion wins ~21%** — consistent in every repetition (1.45/1.18, 1.33/1.04, 1.31/1.06) |

The mechanism in launch counts: each parameter step was twelve elementwise
kernels; it is now one. Over 30 tiny-gpt steps the census shows 570 fused
optimizer ops where the composition launched 6 840 — at tiny-gpt's toy sizes
launch overhead, not arithmetic, was the optimizer's cost. Honest framing:
this is a small-model win; at large sizes arithmetic dominates everything
(the dim-128 scaling probe already has CUDA 4.9x faster than CPU), and the
fusion costs nothing there either — see `scaling.sh` below.

## `scaling.sh` — the model-width curve, CPU vs CUDA (M6)

```bash
bash benches/scaling.sh
```

The measurement behind `auto`'s policy: the same tiny-gpt step at growing
model widths (dim 32 / 64 / 128, headDim following, 100 steps), wall time on
both devices. The launch overhead that dominates toy sizes is fixed cost;
arithmetic grows with the model — the curve shows the GPU pulling away
exactly as the physics says it must.

Measured on the dev machine of record, release build, post-fusion:

| dim | cpu | cuda | ratio |
|---|---|---|---|
| 32 | 1.07 s | 0.70 s | 1.5x |
| 64 | 1.68 s | 1.10 s | 1.5x |
| 128 | 3.5 s | 1.14 s | **3.1x** |

Read the shape, not just the numbers: CUDA is flat from dim 64 to 128
(launch-bound still, arithmetic not yet dominant) while the CPU scales with
the arithmetic — the ratio widens with scale and never inverts. That is why
`auto` is the GPU when one works, at every size, not a policy by width.

## `fib` — native vs interpreter (M5 slice 1)

`fib32.gva` is the standing scalar microbenchmark: recursive fibonacci, the
kind of workload where interpretation overhead is pure. Compile with
`galva build benches/fib32.gva -o /tmp/fib32-native`, run both, compare.

Measured on the dev machine of record, release build, best of several runs:

| variant | fib(32) | fib(35) | output |
|---|---|---|---|
| interpreter (`galva run`) | ~4.0 s | ~18.0 s | 2178309 / 9227465 |
| native (`galva build`) | ~0.01 s | ~0.05 s | identical — byte-for-byte |

Roughly **two orders of magnitude** on scalar recursion — the expected slice-1
result, since dispatch is compiled away entirely. Honest framing: this is a
scalar microbenchmark; the tensor workloads that dominate real programs are
the next slices, and the 7.6%-dispatch measurement in ADR 0002 means compile
alone will not reproduce this ratio there — fusion will be the prize.

Compiled training measurement of record (linear regression, 2000 descent
steps, release runtime, dev machine): compiled 0.03 s, interpreter 0.05 s —
**roughly par**, the ADR-0002 prediction confirmed in practice: both sides
run the same `galva-tensor` kernels, so compilation alone does not accelerate
kernel-dominated training. Fusion is the prize; it has not been claimed yet.
(Trap documented: linking the debug runtime makes compiled programs ~7x
slower than the interpreter — always measure against the release runtime.)

Negative result of record: in-place autodiff accumulation (mutating the
adjoint tensor when uniquely owned) measured **~20% slower**, not faster —
interleaved A/B, 4.8 s vs 5.8 s on the standing workload. Reverted unmerged;
the zip-add fast path in `binary` already writes fresh memory efficiently and
the aliasing bookkeeping costs more than the copies save. Measurement beats
intuition, again.

## `tiny-gpt` end-to-end — native vs interpreter (M5 exit criterion)

`examples/tiny-gpt.gva` compiled with `galva build` and run next to the
interpreter on the same machine of record, release runtime, full workload
(2000 adam steps of the multi-head transformer + generation), single run each:

| variant | wall time | max RSS | output |
|---|---|---|---|
| interpreter (`galva run`) | 47.4 s | 67 MiB | — |
| native (`galva build`) | 46.8 s | **20 MiB** | byte-for-byte identical (diff-verified, all 2000 losses + generated text) |

Two honest readings:

- **Speed: par.** The ADR-0002 prediction holds end-to-end — both sides run
  the same `galva-tensor` kernels, compilation alone does not accelerate a
  kernel-dominated workload. Fusion remains the unclaimed prize.
- **Memory: native wins 3.3×.** The compiled binary owns its tensors with
  exact reference counting instead of interpreter bookkeeping — after fixing
  the one leak found by measurement (see below), it trains in less memory
  than the interpreter, not more.

Negative result of record: the first compiled tiny-gpt leaked linearly —
2 MiB to 790 MiB over a run. Bisection with minimal probes isolated it to one
line: `list.push(tensor)` cloned the tensor into the list but never dropped
the caller's handle, leaking one tensor per push (the adam loop pushes three
lists per step). Fixed in the codegen; the probe suite (`330 MiB → 2 MiB` on
the reproducer) is the regression evidence. Measurement beats reasoning
about ownership on paper, again.

## The fusion campaign (2026-12-08) — tensor-kernel optimization, both sides benefit

One full tiny-gpt training run (2000 adam steps + generation), dev machine of
record, release build. All entries bit-for-bit identical output, verified by
diff against the interpreter oracle at every step — fusion here never means
approximation: every transformation preserves the exact per-element operation
order.

| stage | wall time | note |
|---|---|---|
| session start, native | 46.8 s | leak fixed, before any fusion |
| session start, interpreter | 47.4 s | same kernels |
| **final, native** | **21.5 s** | 2.2× — 18 MiB RSS |
| **final, interpreter** | **22.2 s** | 2.1× — same shared kernels, honest framing: both sides benefit equally |

What carried the win, in measured order of impact:

1. **Vectorized matmul inner loop** — the whale. The op census
   (`GALVA_TENSOR_CENSUS=1`, counts + per-op timing) showed `contract` alone
   at 46.5% of wall time. The rank-1-update inner loop indexed with bounds
   checks LLVM could not elide; the slice-zip form vectorizes. Parallelizing
   across output elements never reorders any element's own accumulation, so
   bit-exact. **2.1× end-to-end, alone.**
2. arrange identity zero-copy, contraction-output double-copy elimination
   (another full copy of every matmul output gone), fused single-pass backward
   kernels (unary ops, same-shape div, softmax — replacing op compositions
   that materialized up to 5 intermediates), nodeless backward (gradient
   arithmetic no longer builds autodiff graph nodes it will never use —
   first-order backward never differentiates itself). Each a few percent at
   most; the census-guided lesson is that elementwise fusion, the ADR-0002
   favorite, is worth little on this workload — the matmul was the prize.

Negative/positive results of record:

- **target-cpu=native: no measurable gain** over the generic build once the
  kernel vectorizes (20.97 s vs 20.6 s, within noise) — short loops on small
  tensors are memory-bound, not ISA-bound. Not adopted; no config added.
- **Build-to-build layout noise on this machine is ±15%.** An early fused
  binary measured 53.8 s against 45.5 s for its predecessor — a "regression"
  that vanished entirely when the same behaviors were A/B-tested inside one
  binary (env-switched: 46.6 vs 46.5). **Methodology rule, standing from
  here: cross-build comparisons are worthless at the 15% level; behavioral
  A/B must be runtime-switchable in a single binary.** GALVA_COPY_IDENTITY
  and GALVA_SCALAR_MATMUL are kept in the tree for exactly this purpose.
- Fusing elementwise chains (the original fusion plan) measured small because
  the census showed mul/add/div/sub/unary combined at ~4% of time. Measure
  first, then aim — the census exists because intuition was wrong twice.

The census itself: `GALVA_TENSOR_CENSUS=1` prints op counts, output elements
and per-op time share at process exit; zero cost when off (one branch per op,
no clock reads). It is the standing profiling tool now that perf/ptrace are
locked down on the dev machine.

## History

| Date | Commit | Wall time | Note |
|---|---|---|---|
| 2026-12-07 | before kernel work | 1:12 (72 s) | baseline |
| 2026-12-07 | binary fast paths | 56 s | same-shape + scalar, incremental walk |
| 2026-12-07 | batched-canonical contract | 19.6 s | contiguous rank-1-update matmul loops |
| 2026-12-07 | arrange incremental | 6.96 s | used everywhere in backward |
| 2026-12-07 | reduce incremental | 4.37 s | 16.4× vs baseline overall |

## Fusion campaign, second round (2026-12-12) — parallel large contractions

The census gained forward/backward splitting (`b_*` rows): backward is 38% of
wall time and — the decisive measurement — its graph machinery (tape walk,
adjoint bookkeeping) costs **nothing measurable**: backward time is almost
entirely leaf kernels, 24.3% of it backward contractions. Compiler-level IR
fusion of the backward pass therefore has no significant CPU upside left on
this workload; the remaining leaf costs are compute and data movement.

Measured facts, dev machine of record, release build, same-binary A/B with
`GALVA_SEQ_MATMUL=1` as the sequential lever:

| probe | sequential | row-parallel | result |
|---|---|---|---|
| tiny-gpt standing workload (matmuls ~262K MACs) | 2.43 s | 2.6-3.3 s | **negative — dispatch cost exceeds the work** |
| 128³ synthetic (2M MACs) | 0.11 s | 0.11 s | wash — the crossover |
| 256³ synthetic (16.7M MACs) | 0.69 s | 0.39 s | **parallel wins 1.8×** |
| 512³ synthetic (134M MACs) | 0.75 s | 0.35 s | **parallel wins 2.1×** |

What shipped: contractions at or above 2^22 MACs split their rows across a
rayon pool — each output element accumulated by exactly one worker in its
exact sequential order, so the result is **bit-for-bit identical** whatever
the scheduling, verified by direct bit-identity tests of both forms in
`galva-tensor` and by the byte-exact tiny-gpt diff. Below the cutoff the
calling thread keeps the work — the standing workload's matmuls are a
hundred times under the wash point, so tiny-gpt neither gains nor loses
(measured: unchanged, bit-identical). The first implementation split one
task per row and lost badly; the measured fix is one contiguous block of
rows per worker. Task granularity is a measurement question, never an
intuition one.

Honest framing: this is a capability for larger models, not a speedup of the
standing workload — tiny-gpt's matmuls are microscopic by design, and the
census says what remains there is compute itself, which is M6's (GPU)
territory, not the CPU compiler's.

### The strided-copy elimination attempt — negative result of record

Following the census, the contraction operand copies looked like the remaining
waste: the canonical layout is a permutation of the operand's storage, so a
strided zero-copy read can in principle replace the copy without changing one
floating-point operation order. Implemented carefully (odometer walks per
canonical group, hoisted allocation, bit-exact by construction) and measured
on the standing workload, same machine: **2.9 s against the 2.4 s baseline —
20% slower, not faster.** The odometer arithmetic and stride jumps inside the
hot loop cost more than the copy, because the copy is precisely what makes
the hot loop contiguous and vectorizable. Reverted unmerged; the copy is the
optimization. Third negative result of the campaign — after in-place
accumulation and per-row parallel tasks — and the reason the arrange share
is accepted as the price of the access pattern, not removable overhead.
