# ADR 0025 — Time-varying drives in `train`

## Status

Accepted — implemented in the interpreter.

## Context

ADR 0023 landed surrogate-gradient BPTT with per-example `input:` drives
that were constants only, and SPEC §12.3 explicitly deferred time-varying
drives in training as future work. M10 then gave `simulate` the temporal
drive (ADR 0024's continuation): a tensor whose `time` axis is consumed one
element per step. Without the same surface inside `train`, a user could
make audio drive spikes but could never *learn* from it — the modality-to-
SNN bridge would stop one step short of the pipeline that justifies it.

## Decision

`train`'s per-example `input:` accepts exactly the same drive shapes
`simulate` accepts, with identical validation:

- a constant — broadcast to every neuron of the population at every step;
- a tensor carrying a `time` axis — one frame per simulation step, the
  non-`time` axes mapped onto the population's neurons row-major; their
  sizes must multiply to the population size, or to 1 to broadcast.

The same three failures, in the same words: a missing `time` axis, a
`time` axis shorter than the run, a channel count that is neither 1 nor
the population size.

**The gradient does not flow through the drive.** Input is data, not a
parameter — each injected frame enters the step's trace as a constant,
exactly like the constant drives already did. No surrogate, no Jacobian
row, no new backward term: the only change is *which* number is injected
at step `i`, and the existing adjoint machinery is untouched.

## Consequences

- `audio(...) → spectrogram(...) → train(..., input: {ears: spec})` is a
  complete supervised SNN pipeline in one language.
- The forward trace and the non-traced simulation share one drive
  implementation, so the two paths cannot drift apart.
- Compiled `train` remains unsupported (spiking compilation is future
  work, unchanged).
