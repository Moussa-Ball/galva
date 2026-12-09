# 0005 — Closures in the compiled backend

## Status

Accepted — implemented after this writing, in slices.

## Context

The spec is one sentence long and binding: "Functions are values. Closures
capture by reference." The oracle implements it by sharing the environment
`Rc`: a closure holds the very scope chain it was created in, so reads see
current values and writes mutate the outer binding — full reference
semantics in both directions.

The compiled backend cannot share scope chains: locals are SSA allocas that
die with their frame. What it *can* reuse is the ownership-proven object
store — the same store layers already use for exactly this problem: several
parties must see one shared, mutable, owned binding (ADR 0004).

## Decision

**Capture analysis is compile-time, exact, and syntactic.** Walking the
lambda body collects the free identifiers that resolve to slots or globals
of the creating scope. Everything else — parameters of the lambda, names
declared inside it — is not a capture.

**A captured variable becomes store-backed in its creating scope.** At the
point the closure is created, each captured variable's value moves into one
shared object store (the closure's capture store). From that point to the
end of the variable's scope, every read and every write of the variable in
the creating scope compiles through the store — the same machinery layer
members use (`obj_get` clones out, `obj_set` clones in and drops the
replaced value once). The closure body reads and writes the same store.
One binding, one owner discipline, reference semantics exactly: reassignment
after creation is visible inside the closure, assignment inside the closure
is visible outside, because both are the same store entry.

**Closures are values with a hidden capture store.** A closure value is the
capture-store handle plus the compile-time specialization key of its body.
Calling one compiles like a function call whose hidden first word is the
store — parameters bind normally, captures resolve through it. This is the
`run`-dispatch design of layers, generalized — deliberately: one proven
mechanism, two surfaces.

**Escaping is free.** Because captures live in the reference-counted store
rather than in frame allocas, a closure that outlives its creating frame is
correct by construction — the store dies when the last clone drops.

## Alternatives considered

- **Capture by value (snapshot at creation).** Rejected: violates the spec's
  "by reference" in both directions — and the oracle is the correctness
  oracle, so a divergence here is a bug by definition.
- **Boxing only the reassigned captures.** Rejected: whether a capture is
  reassigned is a whole-program property the reader cannot see locally;
  uniform store-backing is simpler to reason about and costs one indirect
  read for variables that are captured at all — a rare, deliberate act.
- **Escape analysis to keep non-escaping captures in allocas.** Rejected as
  a first implementation: an optimization that must not change results, to
  revisit when benchmarks say the store round-trips matter.

## Consequences

- Recursion through capture (`fib` referencing itself) works when the
  binding exists at capture time — the store indirection does not change
  name resolution.
- Capture of a capture composes: the inner store holds the outer store's
  clone, ownership recursion already proven by nested layers.
- Honestly outside the first slice: closures as layer members, closures in
  object literals, closures crossing function boundaries as arguments or
  return values — each is the same store discipline but gets its own golden
  tests as it lands. The boundary errors are compile-time, in clear words.
- `crates/galva-eval` golden tests already pin the oracle semantics; the
  compiled backend is measured byte-exact against them.
