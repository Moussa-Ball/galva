# ADR 0007 — `none` safety: optional types inferred from the program's flow

## Status

Accepted.

## Context

SPEC §4 says: "`none` is the only absence of value. A value that may be absent
has an optional type (`text?`) and must be checked before use: `if name != none
{ … }` or `name ?? "default"`." SPEC §5 says annotations are optional and an
unannotated program is "checked exactly as strictly". Pillar 2 (safe before
running) puts this check at compile time.

Three things were missing:

1. The checker had no optional type. `none` was a type of its own, and nothing
   stopped `x + 1` when `x` might be none.
2. The checker did not follow assignments through branches. `name = value`
   inside an `if` defined a new inner binding instead of reassigning the
   nearest one (SPEC §4), so after the branch it had forgotten the write.
3. The interpreter rejected the very check the spec asks for:
   `tensor != none` failed with "cannot mix tensors with none", because a
   tensor on either side sent the comparison into tensor arithmetic.

The spec says what must happen. It does not say what counts as a use, which
checks narrow a type, or how types merge where branches meet. This ADR decides
those rules.

## Decision

**Comparing with `none` works on every value.** `x == none` and `x != none`
are presence checks in both engines, whatever `x` is: tensors, lists, objects,
layers, text, numbers. They never become elementwise tensor comparisons.

**The checker infers `T?` from the program's flow.** A variable has type `T?`
at a point when, on the paths that reach that point, it holds `none` on at
least one and a `T` on another. Where branches meet, types merge:

| merge of | result |
|---|---|
| `T` and `T` | `T` |
| `T` and `none` | `T?` |
| `T?` and `T` or `none` | `T?` |
| two different types | unknown (silent) |

An unknown type merged with `none` gives an optional of unknown. The none
path is certain, so the check still applies.

**Assignment reassigns the nearest binding** (SPEC §4), in the checker as in
the interpreter. A write inside a branch reaches the merge after it.

**A branch that cannot finish does not reach the merge.** A branch whose last
statement is `return`, `break` or `continue` (or an `if` whose branches all end
that way) does not take part. This is what makes `if x == none { return }` a
check.

**Loops may run zero times.** After a `for`, `while`, `repeat` or `every`
body, each variable's type is the merge of its type before the loop and its
type at the end of one pass through the body. The body is checked once, with
the types from before the loop. This misses some errors (one that only shows
on the second pass) but never invents one.

**Checks narrow plain variables.** Inside the branch where a condition is true
(or false), a variable gets a narrower type:

- `x != none` (or `none != x`) is true → `x` is `T`; false → `x` is `none`.
- `x == none` is the opposite.
- `not c` swaps the two cases of `c`.
- `a and b`: when it is true, both narrowings apply, and `b` is checked with
  `a`'s true-narrowing already in force (`x != none and x > 0` is valid).
- `a or b`: when it is false, both false-narrowings apply, and `b` is checked
  with `a`'s false-narrowing (`x == none or x > 0` is valid).
- `if`/`else if`/`else`: each branch sees its own condition as true and every
  earlier condition as false. The implicit "no branch taken" path sees all
  conditions as false.
- `while c { … }`: the body sees `c` as true.

Only plain variable names narrow. Members (`cfg.dropout`) and indexed values
do not, because another reference to the same object can change them.

**`x ?? d` produces `T` when `x` is `T?`**, `d`'s type when `x` is `none`, and
`x`'s type otherwise.

**A use is an operation that needs a real value.** These are uses:

- an operand of an arithmetic operator (`+ - * / % **`) or of `< <= > >=`;
- the target of a compound assignment (`x += 1`);
- the operand of unary `-` or `not`;
- the object of a member access `x.name` (including method calls) or of an
  index `x[i]`;
- the callee of a call `x(…)`;
- the right side of `in`, and the list of a `for` loop.

These are not uses: `==` and `!=`, `??`, assignment, passing as an argument,
returning, putting in a list or object, `print` and interpolation (both print
`none`).

Using a value that is `none` or `T?` is error **E0110**. The message has the
full diagnostic shape: what (`x` may be none here), where (the use), why (the
`none` that reaches it) and the fix (check with `!= none`, or `??`).

**Optional types do not cross function calls yet.** When a call passes `none`
or a `T?`, the parameter's type inside the body is unknown, so the body is
checked in silence. Calls also do not infer optional return types. These
limits keep the first law ("never a false positive"): a body can be correct
for the call sites that pass real values and never use the parameter on the
others. Optional parameters and returns come with checked annotations
(`x: T?`), which are not implemented yet.

## Alternatives considered

- **Runtime checks only.** The interpreter already fails on `none + 1`. But
  pillar 2 puts the error before running, with the fix next to it. Rejected.
- **Required annotations (`x: T?`).** SPEC §5 says inference checks exactly as
  strictly as annotations. Asking web developers to annotate absence goes
  against principle 1. Rejected. Annotations will refine the inference later;
  they do not replace it.
- **Full fixpoint dataflow for loops.** It would catch errors that only show
  on the second pass through a loop. It costs complexity and repeated
  diagnostics. Deferred: one pass plus a merge never reports a false error.
- **Narrowing member paths.** `cfg.dropout != none` cannot be proved stable
  without alias analysis. Rejected for now: binding the member to a local
  (`d = cfg.dropout`) narrows exactly.

## Consequences

- The interpreter accepts `tensor != none`. The divergence recorded in the M5
  notes is resolved, and both engines are covered by parity tests.
- `galva check` reports E0110. It has a page in the English and French docs.
- The checker's assignment rule now follows SPEC §4. Before, writes inside
  branches were invisible after them.
- The rest of M2 (`none` safety across calls through annotations, then units)
  builds on this flow-sensitive core.
