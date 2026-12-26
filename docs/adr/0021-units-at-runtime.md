# ADR 0021 — Units at runtime: erased, normalized to SI base

2026-12-28 · decided with Moussa · extends ADR 0008, implements SPEC §11

## Context

Since ADR 0008, units are checked at compile time and rejected at runtime with an
honest message. M9 makes them executable: neuron dynamics are written in `ms` and
`mV`, `simulate(1s, step: 0.1ms)` passes quantities to the runtime, and `dt` inside
`each step` is a duration. The representation question can no longer be deferred.

ADR 0008 anticipated "scaled floats with dimension metadata". That anticipation was
written before the simulation design existed. Now that it does, the metadata half
does not pull its weight.

## Decision

**Units are erased at runtime.** A quantity is a plain `f64` — the same `Value::Float`
every other number is — normalized to SI base units at the point the literal or
expression is evaluated:

- `20ms` evaluates to `0.02` (seconds).
- `-65mV` evaluates to `-0.065` (volts).
- `5mV / 20ms` evaluates to `0.00025` — volts per second, no tag attached.
- Prefixed units carry their prefix into the scale: `100us` is `0.0001`.

Normalization is a pure function of the unit string — the same multiplicative,
case-sensitive parsing ADR 0008 defined for checking, now also yielding the scale
factor to SI base. One implementation, shared by the checker and both engines.

**Printing is numeric, not unit-aware.** `print(20ms)` prints `0.02`. Reconstructing
the original unit would require exactly the metadata this decision refuses; a user
who wants readable output writes `print("tau = " + tau / 1ms + " ms")` — division by
a unit quantity yields a plain ratio, which is the honest way out and costs nothing.

**The compile-time guarantee is unchanged and is the whole point.** `20ms + 5mV`
still fails before anything runs. Erasure means a bug the checker missed would be
invisible at runtime — which is why the first law of ADR 0008 (silence when unknown,
never a guess) matters more, not less, from here on.

## Alternatives considered

- **Dimension metadata at runtime** (the ADR 0008 anticipation). Every float would
  carry a dimension vector; arithmetic would re-check or re-compose dimensions
  dynamically. Rejected: cost on every numeric operation in the hottest loops of
  the language (a neuron simulation is nothing but float arithmetic), zero benefit —
  the check has already happened statically, and dynamic re-checking of statically
  checked programs catches nothing.
- **Keep the user's written unit for printing** (`20ms` prints `20ms`). Pretty, and
  impossible without per-value metadata — same rejection. Canonical printing of
  dimensions stays available where it is free: in diagnostics, at compile time.
- **Values stored in their written unit, scaled lazily.** `20ms` stored as twenty.
  Rejected: mixing `20ms + 0.5s` would need a conversion at every arithmetic step,
  and `simulate` comparing `t < duration` would depend on which unit each side was
  written in. One canonical representation (SI base) makes every comparison a plain
  float compare.

## Consequences

- The interpreter stops rejecting unit literals; `galva run` executes them.
- The LLVM backend gains the same evaluation (unit literal → scaled constant —
  free at compile time, zero instructions at runtime).
- Parity is structural: both engines normalize with the same shared function.
- SPEC §11 loses the "do not run yet" sentence and gains this section's rules.
- Nothing user-visible changes for dimensionless programs.
