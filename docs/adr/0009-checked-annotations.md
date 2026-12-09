# ADR 0009 — Checked type annotations

## Status

Accepted.

## Context

SPEC §5 says: "Type annotations are optional. When omitted, they are inferred,
and the program is checked exactly as strictly." The parser already accepts
annotations on function parameters (`fn norm(x: [tokens, dim] f32)`), return
types (`-> [tokens, dim] f32`) and constants, with three forms: named types
(`f32`, `list<T>`, unit names), tensor types (`[tokens, dim] bf16`) and
optional types (`T?`).

The checker ignores all of them. `fn f(x: text) = x` called with `f(1)` or
`f(none)` passes in silence, and an annotation on a parameter teaches the body
nothing. This is the last hole of M2: it is also why `none` safety and units
cannot cross function calls — there is no way to declare what a function
expects.

The spec says annotations and inference are equally strict. It does not say
what an annotation means, which types can be written, or what happens when
the two disagree. This ADR decides.

## Decision

**An annotation is a contract in both directions.** Callers must honor it;
the body may rely on it. Inside a function body, an annotated parameter has
the annotated type — even at call sites the checker cannot see, which is what
makes library code checkable. At a call site, an argument whose type is known
must be compatible with the annotation; an unknown argument stays silent, as
always.

**What can be written, and what it means:**

| annotation | meaning |
|---|---|
| `bool`, `text` | exactly that type |
| `i8 i16 i32 i64 u8 u32 u64` | an integer |
| `f16 bf16 f32 f64 fp8 int4` | a float — the checker does not track dtypes yet, so all float annotations are one type; an integer literal argument is accepted, a float is never accepted where an integer is annotated |
| `number` | a dimensionless number (treated as float inside the body) |
| a unit (`ms`, `Nm`, `kHz`) | a quantity of that dimension, as parsed by ADR 0008 |
| `list<T>` | a list whose elements honor `T` |
| `[tokens, dim]` | a tensor whose axes are exactly those names — sizes free; `[dim: 64]` pins a size that a known argument size must equal |
| `T?` | `T` or `none` |

**Tensor axes are names, not positions** (SPEC §6). `[tokens, dim]` matches a
tensor with exactly those two named axes, in that order. An opaque or unknown
axis on either side stays silent, per the first law.

**Optional parameters close the `none` hole.** `fn f(x: text?)` accepts
`none` and accepts `text`; inside the body `x` is `text?` and ADR 0007 applies
in full — the parameter must be narrowed before use. Passing `none` or a
maybe-none value to a parameter *not* annotated optional is error **E0113** at
the call site. ADR 0007's "optional types do not cross calls" limit is lifted
for annotated functions; unannotated ones keep it.

**Return annotations are checked and trusted.** Every `return` in the body
must be compatible with the annotation — a mismatch is E0113 at the return.
Callers then use the annotated type, whether or not the body says more.

**Constants check their value.** `const MAX: i64 = 1000` verifies the value
against the annotation.

**A type that does not exist is error E0114.** `x: tex` is a typo, not a
mystery: the checker names the type it could not resolve. Object types
(`{ field: T }`) are not writable yet — the parser does not accept them in
type position; they arrive with their own slice.

**Annotations are static only.** Neither engine's runtime changes, nothing is
checked twice at run time, and there is no cost in the compiled binary. The
interpreter and the compiler keep ignoring annotations at run time, as they
already do.

## Alternatives considered

- **Annotations as mere documentation.** Rejected — that is what they are
  today, and it is worth nothing: SPEC §5 promises they are checked.
- **Annotations enforced at runtime.** Rejected: pillar 2 is compile-time
  safety, and a check that can be static must not become a runtime cost.
- **dtype checking.** The checker tracks no dtypes anywhere — the tensor
  engine itself is single-precision today. Inventing a dtype lattice the
  runtime cannot back would violate truth-only. Deferred until dtypes exist.
- **Generic size polymorphism.** `[tokens, dim]` already expresses what Galva
  needs because the name is the axis: sizes stay free unless pinned. Anything
  richer is a solution looking for a problem.
- **Annotations on plain variables** (`x: text = "a"`). The syntax does not
  exist in the spec — rejected as scope creep.

## Consequences

- `galva check` reports E0113 (annotation mismatch) and E0114 (unknown type),
  snapshot-tested, documented in EN and FR.
- The standard library becomes checkable: annotating `std/nn.gva` and
  `std/optim.gva` is the immediate follow-up, and their bodies then verify
  even where examples never call them with fully known types.
- `none` safety and units cross annotated function boundaries — M2's last
  structural hole closes.
- SPEC §5 gains the precise rules above.
