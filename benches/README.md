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

## History

| Date | Commit | Wall time | Note |
|---|---|---|---|
| 2026-12-07 | before kernel work | 1:12 (72 s) | baseline |
| 2026-12-07 | binary fast paths | 56 s | same-shape + scalar, incremental walk |
| 2026-12-07 | batched-canonical contract | 19.6 s | contiguous rank-1-update matmul loops |
| 2026-12-07 | arrange incremental | 6.96 s | used everywhere in backward |
| 2026-12-07 | reduce incremental | 4.37 s | 16.4× vs baseline overall |
