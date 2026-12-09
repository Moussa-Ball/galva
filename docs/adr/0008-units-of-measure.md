# ADR 0008 — Units of measure: dimension checking in `galva check`

## Status

Accepted.

## Context

SPEC §11 says: "Numbers can carry physical units. Units are checked at compile
time: `20ms + 5mV` is an error, `5mV / 20ms` has unit `V/s`." It lists base
units (`s m kg A K V Ohm F S Hz N rad deg`) and SI prefixes (`n u m k M G`,
`us` for microseconds), and says tensors can carry a unit (`[6] Nm`).

The spec leaves these questions open: how units compose, whether a bare number
can mix with a quantity, how a multiplicative unit string like `Nm` reads,
what `rad`/`deg` mean for checking, and whether unit values run.

The interpreter today rejects every unit literal at runtime with an honest
message ("physical units arrive with the unit system"). Checking must land
before any runtime semantics — that is what `galva check` is for (SPEC §17:
"type, shape and unit checking only").

## Decision

**A unit is a dimension.** Types carry a dimension: a vector of integer
exponents over six base dimensions — time, length, mass, current, temperature,
angle. `20ms` and `0.02s` are the same type; prefixes scale values, never
dimensions. Two quantities are compatible exactly when their dimensions are
equal.

**Base units decompose into the vector:**

| unit | dimension | | unit | dimension |
|---|---|---|---|---|
| `s` | time | | `V` | mass·length²·time⁻³·current⁻¹ |
| `m` | length | | `Ohm` | mass·length²·time⁻³·current⁻² |
| `kg` | mass — atomic, not `k`·`g` | | `F` | mass⁻¹·length⁻²·time⁴·current² |
| `A` | current | | `S` | mass⁻¹·length⁻²·time³·current² |
| `K` | temperature | | `Hz` | time⁻¹ |
| `N` | mass·length·time⁻² | | `rad`, `deg` | angle |

`rad` and `deg` share the angle dimension — they convert freely, like every
pair of same-dimension units. Angles are tracked even though they are
physically dimensionless, because robotics interfaces (`sense joints: [6] rad`)
depend on the distinction.

**A unit string reads multiplicatively, case-sensitively.** At each position
the longest `prefix + unit` wins over a bare unit: `mV` is millivolt, never
meter·volt; `ms` millisecond; `mm` millimeter. `kg` matches as a base unit
because `g` alone is not one. `Nm` is newton·meter. `s` is the second, `S` the
siemens — case is meaningful. A suffix nothing parses is error **E0111**,
"unknown unit".

**Arithmetic follows the physics:**

- `+` and `-` need the same dimension. `20ms + 5mV` is error **E0112**.
- `< <= > >=` need the same dimension — you cannot order unlike quantities.
- `*` and `/` compose freely: dimensions add or subtract. `5mV / 20ms` has the
  dimension of `V/s`, exactly as the spec says.
- `**` with an integer literal exponent repeats the dimension that many times
  (`(3m) ** 2` is an area). Any other exponent leaves the type unknown —
  silence, never a guess.
- `%` stays dimensionless.

**A bare number is dimensionless, and dimensionless is not zero.** `20ms + 5`
is E0112 like any other mismatch — silently treating `5` as five milliseconds
is exactly the bug units exist to catch. Multiplying or dividing by a bare
number is fine: scaling never changes a dimension.

**The first law holds.** When either side of an operation is unknown, the
checker stays silent. Units flow through user function calls the way shapes
already do, because calls are checked with the arguments' real types.

**Quantities print canonically in diagnostics.** A dimension renders by
greedy decomposition over the derived units (`V`, `Hz`, `N`, `Ohm`, `F`, `S`),
then the base ones — so the mismatch message says `V` and `s`, and `mV/ms`
prints as `V/s`, the spec's own example.

**Scope: checking only.** This ADR changes `galva check` and nothing else. The
interpreter keeps its honest rejection of unit literals at runtime; the
runtime representation of quantities (scaled floats with dimension metadata)
arrives with the brain-inspired runtime of M9, where units are used.
Checked type annotations (`tau: ms`, `[6] Nm` in `sense`/`act`) are the next
checker slice — they refine this one, they do not replace it.

## Alternatives considered

- **Runtime values first.** Tempting, because a program that passes `check`
  but cannot `run` reads oddly. Rejected: the spec's promise is compile-time
  checking; the only programs using units today are neuron and robot
  descriptions whose runtime is M9/M10. Shipping checking now means the
  diagnostics, the grammar and the algebra are real when the runtime arrives.
- **Bare numbers coerce to any dimension.** `20ms + 5` would pass silently.
  That is the bug the feature exists to catch — rejected.
- **Angles dimensionless.** `rad` and `deg` would merge with plain numbers,
  and a torque/angle confusion in a robot interface would pass. Rejected.
- **Simple-minded unit strings.** Treating `Nm` as one opaque name cannot
  compose (`Nm / m` should be `N`). Rejected — multiplicative parsing is the
  only way the algebra closes.

## Consequences

- `galva check` reports E0111 (unknown unit) and E0112 (mismatched units),
  each snapshot-tested and documented in EN and FR.
- The checker grows a dimension algebra; types carry dimensions end to end,
  through assignments, branches, merges and function calls.
- SPEC §11 gains the precise rules above.
- Nothing changes at runtime: programs using units still cannot execute, and
  the error message continues to say so honestly.
