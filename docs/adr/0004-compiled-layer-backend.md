# 0004. Compiled layer backend

- Status: accepted
- Date: 2026-12-09

## Context

ADR 0003 fixed the instantiation semantics and the reference interpreter is
the oracle for them: construction-order member evaluation, definition-scope
capture, uniform member access, no `this`. The native compiler must reproduce
exactly that semantics while keeping the subset's invariants: static typing
at every use site, exact ownership, byte-exact output. Layers are the
structural heart of real models — `examples-planned/gpt-oss.gva` is blocked on them —
so this is the last large semantic gap between the two engines.

The design questions the interpreter never had to answer:

1. What is a layer instance at runtime, and who owns its members?
2. When is the constructor body compiled, and how are member types known
   statically at access sites?
3. Inside `run`, members are used by name and **assignment to a member
   writes the member** — `w = descend(w, loss, lr)` must update the model,
   not a local. How does that map onto the slot machinery?
4. How do `repeat` chains type-check, when their blocks are heterogeneous
   and their count is a runtime value? — answered in the implementation:
   the runtime chain is a plain list of object handles, the compile-time
   chain type is the fixed sequence of line layer types. Invocation runs a
   runtime block loop with the lines statically unrolled inside it, so
   heterogeneous blocks dispatch statically and the count stays runtime.
   The flowing value must keep one type line to line — a compile error in
   clear words otherwise.

## Decision

**An instance is the object runtime store, reused.** Members live in the same
ordered key store objects use — one ownership implementation, already proven:
clone on write, drop on death, replacement drops exactly once. What makes a
value a *layer* rather than an object is compile-time knowledge only; the
runtime never needs to tell them apart because dispatch is static.

**Instantiation compiles a constructor specialization.** `Linear(4, 3, seed: 1)`
compiles like a function call: argument binding is resolved at compile time
by the same permutation rules, and the member assignments compile as a body
that evaluates each member in order and writes it into the instance with the
object store's write primitive. Member types are therefore static — they are
the types of the compiling expressions — and are recorded in a compile-time
table keyed by the constructor's specialization name. Member access
`lin.w` reads that table, exactly the way object member access reads the
object shape registry.

**`run` compiles as a hidden-instance function.** Calling the instance
compiles as a direct static call to the layer's `run` specialization with
the instance handle passed as a hidden first parameter. Inside `run`:

- reading a member or parameter name compiles as a member read on the hidden
  instance — a clone, used and dropped by the usual discipline;
- **assigning to a member name compiles as a store write** — the previous
  value drops exactly once — never as a local rebinding. This is what makes
  `w = descend(w, loss, lr)` update the model, matching the oracle where the
  construction environment itself is rebound.

Parameter members never reassigned stay what they are: plain members.

**Layer types propagate through specialization keys.** A layer type is
identified by its layer name — one declaration, one type, since member types
are fixed by the declaration body. Instances may cross function boundaries:
the parameter carries the layer type in the specialization key, and member
access inside the callee reads the same compile-time table.

**`repeat` chains are honestly deferred.** A chain's blocks are heterogeneous
types and its count is a runtime value — neither homogeneous compiled lists
nor static unrolling can represent it without either type-erased indirect
dispatch or compile-time iteration counts. Both are real designs, neither is
small. The first slices reject member-position `repeat` in the compiler with
a clear error; oracle semantics and golden tests already pin what must
eventually reproduce.

## Alternatives considered

- **Static elaboration — running the constructor at compile time.**
  Rejected: constructor arguments are runtime values in general (seeds,
  dimensions read from data), and weights initialization is runtime work.
  The compiler only needs member *types* to be static, not member values.
- **A dedicated runtime store for instances.** Rejected: it would duplicate
  the object store's ownership logic exactly, and every duplication is a
  double-free waiting to happen. One store, one discipline.
- **Copying members into `run`'s frame.** Rejected by ADR 0003: the optimizer
  would update copies and the model would never learn. The hidden-instance
  design makes reads and writes hit the same store the constructor filled.
- **Type-erased chains with indirect dispatch.** Deferred, not rejected:
  it is the likely endgame for heterogeneous chains, but it needs a runtime
  vtable of `run` specializations that does not exist yet.

## Consequences

- `examples/mlp-std.gva`-style models gain a compiled layer form; xor-scale
  training through user-defined layers becomes natively compilable.
- The subset gains one honest boundary error — member-position `repeat` —
  documented like the others, with the oracle's semantics already golden-tested
  for the day the chain backend lands.
- Ownership invariants do not change: every clone drops exactly once, writes
  drop the previous value, the instance itself drops its members when its
  last handle dies — reusing the object store's proofs.
- The `weights` shape-list builtin must exist in the native runtime for real
  constructors; it is a small kernel addition next to `randn`, not a design
  question.
