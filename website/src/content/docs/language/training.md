---
title: Training
description: train() is the manual loop written once — backward, detached updates, optimizers in plain Galva.
---

**Available** — `train` runs today, and it is exactly what it looks like: the manual training loop, written once, in the open. Nothing magical happens inside it.

<!-- galva: fragment -->
```galva
use galva.optim

train(model, data, epochs: 400, optimizer: AdamW(0.1, weightDecay: 0.0), loss: mse)
```

## What train does, precisely

- The **trainable parameters** are the tensor members of the model instance, recursively into member layers, in declaration order.
- `data` is an object with `input` and `target` tensors sharing a leading `batch` axis — what `batched` prepares. Each step slices one batch, computes `loss(model(input), target)`, calls `backward()`, and lets the optimizer rebind every parameter to a fresh detached leaf.
- The **optimizer is plain Galva you can read** in `galva.optim` — `AdamW(lr)` is an object carrying its moments, its `step` returning the updated parameters. The detach contract is the one the manual loop documents: updates are never part of the autodiff graph. Each Adam step runs through the engine's fused primitive (`adamFused`) — one kernel instead of twelve on device, byte-identical to the composition it replaces, which `std/optim.gva` keeps written out line by line as the readable reference.
- `loss:` is an ordinary function value of `(prediction, target)` — a lambda, a library function, anything callable.

`examples/train-xor.gva` learns XOR end to end through two nested member layers — predictions come out exact.

## The manual loop, when you want control

Everything `train` does, you can write yourself — the same machinery, line by line:

```galva
use galva.nn

batch = 4
dimIn = 1
dim = 1
inputs  = tensor([[0], [1], [2], [3]], axes: [batch, dimIn])
targets = tensor([[1], [3], [5], [7]], axes: [batch, dim])
w = randn([dimIn, dim], seed: 1) * 0.5
b = zeros([dim])

for step in 1..400 {
  pred = linear(inputs, w) + b
  loss = mseLoss(pred, targets)
  loss.backward()
  w = w.descend(0.05)
  b = b.descend(0.05)
}
print(linear(inputs, w) + b)   // [1, 3, 5, 7] — y = 2x + 1 recovered
```

`backward()` fills `.grad` on every leaf, `descend` returns a fresh detached leaf, and optimizer arithmetic in `galva.optim` detaches for the same reason: an update must never join the autodiff graph, or training cost goes quadratic. This is written in the open in the library — the promise of progressive power is that you can read it, copy it, and change it.
