# 0003. Layer instantiation semantics

- Status: accepted
- Date: 2026-12-08

## Context

SPEC §9 defines the shape of `layer` — parameters in parentheses, members as
assignments, computation in `run` — but leaves the instantiation semantics
unwritten: what exactly happens when `Linear(dim, hidden)` is called, what
`run` sees, and what member access means. The reference interpreter needed
answers to these questions before any backend could implement layers, because
the interpreter is the correctness oracle every backend is measured against.

## Decision

A layer declaration is a **value** — the constructor — capturing its definition
environment, exactly like a closure. Member expressions may therefore read
whatever was in scope where the layer was written.

**Instantiation** — calling the constructor — evaluates in a fresh construction
environment whose parent is the captured definition environment:

1. Parameters bind with the function-call rules: positional arguments fill in
   order, named arguments fill by parameter name, defaults evaluate in the
   construction environment (so a default may use earlier parameters).
2. Member declarations then evaluate in order, each one visible to the next.
   Members are plain `name = value` declarations — they never assign into an
   outer scope, even when the name exists there.

**Running** — calling the instance — evaluates the `run` block in a scope whose
parent is the construction environment. Inside `run`, members and parameters
are used by name; there is no `this`. A layer without a `run` block cannot be
called, in clear words.

**Member access** — `instance.name` — reads the construction environment, so
both members and parameters are visible uniformly from outside.

## Alternatives considered

- **Members as a plain object.** An instance could be exactly what
  `{ name: value }` produces, with `run` desugared to a closure stored in it.
  Rejected: a layer is callable, which objects are not, and the type must stay
  visible for what it is — error messages, shape checking, and eventually the
  compiler's whole-model optimization all need to tell a layer from a bag of
  fields.
- **Copying members into each `run` call.** Rejected: trainable weights must
  be the same objects across calls, or the optimizer updates copies and the
  model never learns.
- **Implicit `this` or self-importing scope.** Rejected by the spec itself:
  names are used directly, there is no `this`.

## Consequences

- Nesting falls out for free: a member that is itself a layer instance is a
  value like any other, and calling it inside `run` composes.
- The construction environment is shared by reference: members hold their
  values, and a trainable tensor member is the same object the optimizer will
  update — no copying, no hidden synchronization. Writes are symmetric with
  reads: `instance.name = value` assigns the nearest binding of the
  construction environment, exactly what an assignment inside `run` does, so
  there is precisely one place a member lives. Writing a name the layer does
  not have is an error — unlike objects, a layer's surface is fixed at
  construction.
- Still honestly outside: `repeat n as i` in member position, `copies` /
  `spread` expert parallelism, `model` save/load, `@precision`. These are
  compile-time or runtime errors in clear words, never silent misreads.
- Backends must reproduce exactly this: the same binding rules, the same
  evaluation order, the same visibility. The golden tests in
  `crates/galva-eval/tests/layers.rs` are the oracle.
