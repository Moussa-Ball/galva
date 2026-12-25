# ADR 0012 — The train construct

## Status

Proposed — specifies how `train(model, data, epochs:, optimizer:, loss:)` executes,
grounded in the machinery that exists today.

## Context

`train` is the signature construct of the language — `examples-planned/hello-gpt.gva` on the front
page shows it, SPEC §10 writes it, and it parses today without executing. M4
cannot close while the flagship example is a promise. The manual loop exists
and is documented (SPEC §10 "implemented today"): `loss.backward()`,
`w.descend(lr)`, `detach`, Adam in `galva.optim`. The progressive-power rule
(AGENTS.md §9) settles the architecture before it starts: `train` must be the
manual loop, not magic above it.

The hard problem is mutation. In the manual loop the user reassigns
`w = w.descend(lr)` — plain variable rebinding. Inside `train`, the parameters
belong to the model: they are tensor members of the layer instance's
environment. What exists today makes the answer possible without new semantics:
layer instance environments are ordinary mutable scopes, and rebinding a name
in them is exactly what the manual loop already does.

## Decision

```galva
train(model, data, epochs: 3, optimizer: AdamW(lr: 3e-4), loss: crossEntropy)
```

**`train` is the manual loop, written once in the library.** It desugars
conceptually — and observably — to:

```
for epoch in 1..epochs {
  for batch in 0..data.batches {
    loss = loss_fn(model(data.input[batch]), data.target[batch])
    loss.backward()
    params = optimizer.step(params)   // fresh detached leaves, same order
    // train rebinds every member in the instance environment
  }
}
```

*Implementation note, amended after the fact:* the desugaring first sketched
`optimizer.step(model)`. The language has no reflection — plain Galva cannot
enumerate a layer's members — so enumeration happens where the environments
live: `train` collects the trainable tensors in declaration order, passes them
as a list, and rebinds the members with what `step` returns. The optimizer
stays plain Galva; only enumeration and rebinding are the engine's, and the
detach contract is exactly the one this ADR promised.

The pieces, precisely:

1. **Trainable parameters are the tensor members of the model instance,
   recursively.** A layer instance's tensor members are its parameters; members
   that are themselves layer instances contribute theirs. The traversal order
   is declaration order, deterministic — optimizer state aligns with it. No
   annotation needed in the first version: every tensor member of a model is
   trainable, because that is what tensor members of layers *are*.

2. **`data` is an object with `input` and `target` tensors sharing a leading
   `batch` axis** — exactly what `batched` produces or the user assembles.
   `train` slices both per step. Texts and images flow in through the data
   sources of ADR 0011; nothing in `train` knows or cares where the tensors
   came from.

3. **An optimizer is an object value** built by a constructor —
   `AdamW(lr: 3e-4)` — carrying its own state (first and second moments) in
   lists parallel to the parameter traversal. `step(model)` computes each
   update with tensor arithmetic and **rebinds the member in the instance
   environment to a fresh detached leaf** — the very same contract SPEC §10
   documents for the manual loop, because it is the same operation. Optimizers
   live in `galva.optim`, plain Galva the user can read; `AdamW` the first one.

4. **`loss:` is an ordinary function value.** `crossEntropy` exists; a lambda
   or any user function of `(prediction, target)` works the same. Nothing is
   special-cased.

5. **What train returns**: the trained model — the same instance, mutated in
   place — so `train` can be the last statement or its result ignored.
   Training progress printing is the user's `every` inside custom loops, or a
   later `progress:` option honestly deferred.

## Consequences

- SPEC §10's high-level form stops being aspirational; the exact semantics
  above replace the sketch. `examples-planned/hello-gpt.gva` itself still needs `GPT`, `tokenize`
  and `generate` — library pieces beyond this ADR — so the front page keeps
  its "runs as the milestones land" honesty until those exist; what stops
  being a promise here is the construct itself.
- `loss.learn(optimizer)` in the low-level form is covered by the same
  machinery and specified in the same breath, or honestly cut from the spec
  if the slice shows it adds nothing over `backward` + `step`.
- No new mutation semantics enter the language: rebinding in scopes is all
  that happens, and it was already there.
- Deferred honestly: `device:` (interpreter is CPU), `grad(f, wrt:)`,
  gradient accumulation across micro-batches, learning-rate schedules beyond
  what AdamW already applies, `model.save` (M4's remaining serialization
  question, not this ADR).
