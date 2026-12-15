# 0016 — The fusion campaign's measured facts, and what they do and do not justify

- **Status:** accepted
- **Date:** 2026-12-12

## Context

ADR 0002 opened the native compiler with a measurement: backward is most of
the runtime, forward kernels the rest, dispatch a few percent — so the
compiler's value would be fusion and memory planning, not removing
interpretation. M5's scope line names operation fusion and memory planning.
Two years of slices later the census (`GALVA_TENSOR_CENSUS=1`, now with
forward/backward splitting) gives the definitive picture on the standing
tiny-gpt workload, and the campaign needed its facts written down before any
further architecture was built on intuition.

## The measured facts

1. Backward is 38% of wall time, and its graph machinery — tape walk,
   adjoint bookkeeping, allocation — costs **nothing measurable**: backward
   time is almost entirely leaf kernels (24.3% backward contractions, the
   rest elementwise and reductions). There is no interpretation-like
   overhead left for an IR to remove.
2. Contraction is the whale (36% across both passes) and it is compute —
   real multiply-accumulates already vectorized. On CPU the only lever left
   on it is core parallelism; contraction rows are independent output
   elements, so row-parallel execution is bit-for-bit identical by
   construction.
3. Row-parallel contraction measured: a loss below the wash point
   (tiny-gpt's matmuls are microscopic, ~262K MACs), a wash at 2M MACs,
   1.8-2.1x above 16M MACs. It ships behind a measured 2^22-MAC cutoff:
   capability for large models, zero effect on the standing workload.
4. Axis-permutation copies (`arrange`) cost 10.1% of wall time — but see
   the decision section: attempting to eliminate them measured slower, so
   most of that 10% is the price of contiguous vectorized access, not waste.
5. Elementwise chains — ADR 0002's original fusion hope — total under 10%
   even before counting that much of them is single ops rather than fusable
   chains.

## Decision

- Ship row-parallel contraction behind the measured cutoff, with the
  bit-identity of both forms pinned by direct tests. (Done, this commit.)
- The arrange copies in the contraction path were attacked directly —
  kernel-level memory planning both engines would have shared: the operands'
  canonical layouts are permutations of their storage, so a strided zero-copy
  read of the first operand replaced its copy without changing one
  floating-point operation order. **Measured: 20% slower, not faster — the
  experiment was reverted unmerged.** The odometer arithmetic and strided
  reads inside the hot loop cost more than the copy ever did, because the
  copy is exactly what makes the hot loop contiguous and vectorizable. The
  canonicalization copy is not the overhead it looks like in the census —
  it is the optimization. This is the campaign's third documented negative
  result, and the reason the remaining arrange cost is accepted as largely
  irreducible at these shapes on this kernel architecture.
- Defer the compiler-level tensor IR (decision 2 of ADR 0002) rather than
  build it now: its measured CPU ceiling on the standing workload is the
  elementwise share, under 10%, against multi-session architecture cost.
  The IR is not rejected — it is sequenced to where measurement says it
  matters: M6, where fusion into GPU kernels is the dominant lever and the
  same IR serves both the optimizer and the CUDA backend. If a future census
  on a real workload shows elementwise chains dominating, the decision
  revisits itself — measurement beats intuition, in both directions.

## Alternatives considered

- **Build the IR now because the roadmap's scope line names fusion.** The
  roadmap also says the work proceeds in slices validated by measurement;
  the measurements say the CPU upside does not pay for the architecture.
  Building it anyway would be satisfying the letter while violating the
  method that the letter serves.
- **Parallelize everything regardless of size.** Measured slower below the
  wash point — dispatch cost exceeds the work on tiny-gpt's microscopic
  matmuls. Negative results are documented in benches/README.md, not hidden.
- **Vectorize the reduction axis.** Rejected on bit-exactness discipline:
  reassociating floating-point sums makes results hardware-dependent, which
  breaks the oracle parity the whole project is verified against.

## Consequences

- `benches/README.md` carries the second-round numbers, including the
  negative ones, next to hardware and commands.
- The roadmap's M5 fusion entry is updated to state what is done, what is
  measured-not-worth-it on CPU, and where the IR is sequenced.
- Nothing user-visible changes: bit-exactness is the license of every
  transformation here, and the parity suite is the proof.
