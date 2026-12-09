# ADR 0006 — `every N steps`: the loop cadence sugar

## Status

Accepted.

## Context

SPEC §10 shows `every 100 steps { print("step {step}  loss {loss}") }` inside
training loops and says only: "valid inside a loop that provides a step
counter". The parser already produces `StmtKind::Every { period, steps, body }`
but neither the interpreter nor the compiler implements it, and the spec
leaves three questions open: which counter, when exactly does the body fire,
and when is the period evaluated. Training loops are the heartbeat of every
Galva program; this sugar must be exactly defined, not approximately.

## Decision

**Every loop iteration carries an implicit counter.** Every `for`, `while` and
`repeat` loop counts its iterations starting at 0. The counter is not a
variable — it cannot be read, assigned or shadowed; it exists solely as the
cadence reference for `every`.

**`every N steps { body }` refers to the nearest enclosing loop.** When the
loop's counter value satisfies `counter % N == 0`, the body runs at that point
in the iteration, in source order with the surrounding statements. Because the
counter starts at 0 and `0 % N == 0`, the body fires on the first iteration —
the initial loss print a training loop always wants — then every N iterations.

**The period is an ordinary expression, evaluated at each check.** `every`
compiles and interprets as exactly `if counter % N == 0 { body }`. There is no
hidden caching: if the period expression reads a variable, its current value
applies. `steps` is optional context noise (`every 100 { … }` is the same
statement) — the word exists because training loops read aloud well.

**Outside any loop, `every` is a compile-time error** in the compiled backend
and a runtime error in the interpreter (the interpreter has no compile phase;
the error fires the first time the statement is evaluated, before any use).

**`when` is out of scope here.** It parses today and stays unimplemented until
its own ADR — `when` is event-sugar for the debugging milestone (M7), not the
training loop.

## Alternatives considered

- **Counter starts at 1 / fires after N full iterations.** Reads naturally
  ("every 100 steps" = once 100 steps are done) but never prints the initial
  loss — and every training transcript in existence starts with step 0.
  Rejected: the first iteration is the one print you cannot write by hand
  inside the loop without duplicating the body outside it.
- **The counter is the loop variable.** `for i in 0..n` already has `i`, but
  `for batch in data` has no numeric variable, and `while` loops have none
  either. Rejected: the cadence must work in every loop shape.
- **The period evaluated once at loop entry.** Faster by a modulo, but a
  hidden evaluation-time rule the user cannot see. Rejected: `every` is
  exactly an `if` — no magic, per the progressive-power principle.

## Consequences

- The desugaring is the spec: `every N steps { body }` inside a loop is
  precisely `if <that loop's counter> % N == 0 { body }`. Anyone can explain
  it in one sentence, and the implementation in both engines is literally
  that rewrite plus the counter.
- SPEC §10 gains the precise paragraph; the oracle implements first, golden
  tests pin the firing cadence, and the compiled backend follows with parity
  tests — the usual order.
