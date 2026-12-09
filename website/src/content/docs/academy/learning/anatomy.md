---
title: Anatomy of a training loop
description: The full industrial loop — standard library, Adam optimizer, all the pieces the field actually uses — dissected on a real regression.
---

> **Part 2 — lesson 3.** You have seen learning twice, bare-handed. Now the same loop dressed for industry — every piece a professional recognizes.

The XOR loop wrote everything by hand: the weighted vote, the optimizer, the dials. That was the right way to learn — nothing hidden. But Galva's standard library is written in Galva itself, and its whole purpose is that you can read every machine you use. Let us re-dress the loop the way it is actually worn.

Open `std/nn.gva` and `std/optim.gva` in the repository while you read this. Everything in them is plain Galva — there is no magic layer anywhere in the stack.

## The pieces, professionalized

<div class="dissect">
<div class="dissect-row"><div class="dissect-code">use galva.nn
use galva.optim</div><div class="dissect-note">The standard library — modules written in Galva, compiled and checked like your own code. <code>use</code> brings their exported machines into scope.</div></div>
<div class="dissect-row"><div class="dissect-code">w = weights(dimIn, dim, seed)</div><div class="dissect-note">Initialization is not a detail. Too large, the machine's signals explode; too small, they fade to nothing before reaching the end. The library's initializer scales weights by the layer sizes — the same Glorot scaling every framework uses. You can read its arithmetic; it is eight lines.</div></div>
<div class="dissect-row"><div class="dissect-code">pred = linear(inputs, w) + b</div><div class="dissect-note"><code>linear</code> is the weighted vote with its proper name — the operation you know as the dot product over the shared axis. In industry jargon this is a "fully-connected layer". Same machine, shorter casing.</div></div>
<div class="dissect-row"><div class="dissect-code">p, m, v = adam(p, m, v, lrT)</div><div class="dissect-note"><strong>Adam</strong> — the optimizer nearly everyone uses. Read it as a smarter way to turn dials: plain descent uses only today's gradient; Adam keeps a per-dial memory of recent gradients (<code>m</code>, momentum — keep turning the way you have been turning) and of their sizes (<code>v</code> — quiet dials get bigger turns, noisy dials smaller ones). Twenty lines of Galva in <code>std/optim.gva</code>, and behind those twenty lines sits a decade of the industry's training runs.</div></div>
</div>

The full loop — from `examples/mlp-std.gva`, a real program the test suite trains:

```galva
use galva.nn
use galva.optim

for step in 1..2000 {
  h = relu(linear(inputs, w1) + b1)
  logits = h.dot(w2, over: [dim]) + b2
  loss = crossEntropy(logits, targets)
  loss.backward()

  lrT = adamLr(lr, step)
  updated = []
  for i in 0..len(params) {
    pNext, mNext, vNext = adam(params[i], ms[i], vs[i], lrT)
    updated.push(pNext)
    msNext.push(mNext)
    vsNext.push(vNext)
  }
  w1, w2, b1, b2 = updated
  params = updated
  ms = msNext
  vs = vsNext
}
```

The organs are unchanged — forward, error, loss, backward, step — but now the step is carried by machines with names, memories, and honest arithmetic you can open.

## The depth you now have

Stop and take stock, because this is the moment most people never reach. A practitioner interviews for an AI job and is asked: *what happens inside model.fit()?* You can answer at a depth most cannot — because you have built the contents three times, at three sizes:

1. **one dial**, turning itself toward 2 — the principle, naked;
2. **a committee**, learning what no single neuron can — the necessity of depth;
3. **the industrial loop** — initializers, losses, Adam — the same organs, engineered.

Everything left in the academy is arrangement. Transformers, convolutions, diffusion: bigger machines, more elaborate committees, same five organs. The mystery is already dead. What remains is the fascination — which is better.

## Try it yourself

Open `std/optim.gva` and read `adam` in full — it is twenty lines, and after this lesson every line is legible to you. That experience, reading the machine a trillion-dollar industry runs on and finding it *readable*, is exactly what Galva exists to make normal.

**Next: [Part 3 — the architecture zoo](/academy/zoo/neuron/). You know how machines learn. Now: the species.**
