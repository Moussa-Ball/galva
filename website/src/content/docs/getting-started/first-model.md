---
title: Your first model
description: A guided tour of a first Galva program, line by line.
---

:::caution[Preview]
This exact program does not run yet — `GPT` and `generate` are still being built, though `train` itself executes today (see [training](/language/training/)). This page is a guided tour of how the goal reads: every line parses in the compiler.
:::

<!-- galva: planned -->
```galva
use galva

tok   = trainTokenizer("corpus/*.txt", vocab: 32000)
model = GPT(vocab: 32000, dim: 512, layers: 8)
data  = tok.encodeFile("corpus/*.txt") -> batch(64)

train(model, data, epochs: 3, device: auto)
print(model.generate("Once upon a time"))
```

Line by line:

**`use galva`** brings the standard library into scope.

**`model = GPT(...)`** builds a small GPT. No `new`, no class, no constructor ceremony — calling the model is enough. Notice what is *not* here: no device placement, no dtype juggling, no random seed boilerplate.

**`tok = trainTokenizer(...)`** trains the tokenizer on the corpus itself — byte-pair encoding, a small model you own like any other. This piece exists today: it runs in the interpreter and compiles natively, byte-exact in both.

**`data = tok.encodeFile(...) -> batch(64)`** reads like a diagram: encode the corpus once, batch the stream. The arrow `->` is the data-flow pipe — `a -> f(b)` means `f(a, b)`.

**`train(model, data, epochs: 3, device: auto)`** trains with named arguments — you always know what each value means. `device: auto` picks the GPU when one is available and the CPU otherwise.

**`print(model.generate(...))`** generates text.

## When you outgrow the shortcut

Everything the shortcuts do, you can write yourself — the language scales down to raw loops, manual gradients and custom kernels without changing grammar. See [layers and models](/language/layers-and-models/) for the next step.
