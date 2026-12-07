---
title: What is Galva?
description: Galva is an open-source programming language designed for artificial intelligence — readable first, checked before it runs, fast when it runs.
---

Galva is an open-source programming language designed for artificial intelligence.

Most AI code is hard to read because dimensions are anonymous numbers, and hard to debug because mistakes are only discovered while training runs. Galva is designed around five promises:

1. **Readable** — dimensions have names, data flows forward, and there is almost nothing to memorize.
2. **Checked before it runs** — shapes, dtypes, devices and physical units are verified at compile time.
3. **Fast** — programs compile to native machine code on CPU and GPU.
4. **Debuggable learning** — NaN tracing, gradient health and replay of a failing step.
5. **Yours** — open source under Apache-2.0 OR MIT, forever.

## Honest status

Galva is in early development. The language design is written down in full — the specification is the source of truth — and the compiler is being built milestone by milestone, in the open. Everything on this site that is not yet runnable says so plainly.

What exists today:

- The complete specification of the language.
- A lexer and parser that understand the full grammar — every example on this site parses.
- `galva check`, which reports problems in a file with explanations written for humans.
- `galva fmt`, which normalizes the layout of a file.
- `galva run`, which executes the scalar subset of the language — numbers, text, booleans — plus named-axis tensors with autodiff,
  lists, objects, functions, closures, pipes and control flow. FizzBuzz, Fibonacci and
  plain programs run today.

What does not exist yet: tensors, layers, training — the machine learning itself. That is
what the next milestones build.

## The shape of a Galva program

```galva
use galva

model = GPT(vocab: 32000, dim: 512, layers: 8)
data  = text("corpus/*.txt") -> tokenize("bpe") -> batch(64)

train(model, data, epochs: 3, device: auto)
print(model.generate("Once upon a time"))
```

Five lines. No boilerplate, no shape bookkeeping, no device management — and everything in it is checked before anything runs.
