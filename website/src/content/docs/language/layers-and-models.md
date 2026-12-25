---
title: Layers and models
description: layer and model are the only two composition keywords in Galva — plain data in, computation in run.
---

Composition in Galva is built from two keywords: `layer` for a piece of a network, `model` for the whole thing. Both are the same shape: parameters in parentheses, sub-parts as assignments, computation in `run`.

> **Status — available in both engines.** Construction, `run`, member reads and writes,
> nesting, objects as members, lists of layers, `repeat` chains in member position and the
> pipe through them compile to native code today, byte-exact with the reference interpreter —
> the parity suite covers each of these. Still planned: `copies` / `spread: gpus` expert
> parallelism, `model` saving and loading, printing a layer value, and the high-level
> helpers the example below uses (`top`, `pick`, `swiglu`). The examples show the full
> design, and the parts that are not implemented yet say so when reached.

<!-- galva: planned -->
```galva
layer Experts(dim, hidden, experts, expertsPerToken) {
  norm   = RMSNorm(dim)
  router = Linear(dim, experts)
  up     = Linear(dim, hidden * 2, copies: experts, spread: gpus)
  down   = Linear(hidden, dim,     copies: experts, spread: gpus)

  run(x) {
    h    = norm(x)
    best = router(h).top(expertsPerToken)
    y    = h -> up.pick(best) -> swiglu(limit: 7) -> down.pick(best)
    return x + sum(y * softmax(best.scores), over: expertsPerToken)
  }
}
```

- **No `this`, no classes.** Assigned names are simply the parts of the layer.
- **`copies` and `spread: gpus`** declare expert parallelism in one place — the compiler and runtime handle placement, you never write rank arithmetic.
- **`run(x)`** is the forward pass. It is ordinary Galva code: anything you can write elsewhere, you can write here.

## Models are the same, one level up

<!-- galva: planned -->
```galva
model GptOss(config) {
  embed  = Embedding(config.vocab, config.dim)
  blocks = repeat config.layers as i {
    Attention(config, sliding: i % 2 == 0)
    Experts(config)
  }
  norm   = RMSNorm(config.dim)
  output = Linear(config.dim, config.vocab, bias: false)

  run(tokens) {
    return tokens -> embed -> blocks -> norm -> output
  }
}
```

`repeat n as i { ... }` in a member position builds the chain of blocks, with `i` available per iteration — here it alternates sliding-window and full attention, the way the real architecture does.

The complete file — attention, experts, model — is about sixty lines and parses in the compiler today. See it in `examples-planned/gpt-oss.gva` in the repository.

## The standard library layers

**Available** — `galva.nn` provides ready-made layers in plain Galva, readable end to end in `std/nn.gva`. Write `use galva` bare instead and you get the whole standard library — every module, exactly as if each `use galva.<name>` line were written out. A layer is not decoration: `train` discovers trainable parameters by traversing layer members, so a weight matrix must *live in a layer* to be trained by it:

```galva
use galva.nn

dimIn  = 3
hidden = 4
vocab  = 5
dim    = 6

lin = Linear(dimIn, hidden, seed: 1)    // y = x · w + b — w and b train
emb = Embedding(vocab, dim, seed: 2)    // the vocabulary case of gather — the table trains
```

`Linear` consumes the `dimIn` axis and produces `dim` — the residual stream's name. Chaining layers is one honest rename at the boundary, exactly the line attention writes internally:

<!-- galva: fragment -->
```galva
return second(first(x).rename(dim, dimIn))
```

`Embedding` covers the vocabulary case. A positional table is the same three lines with the axis named `tokens` — write it where you use it, because the axis name is the caller's meaning and no wrapper can guess it. `examples/train-xor.gva` trains through both kinds of members end to end — and compiles natively, byte-exact against the interpreter: layers, the optimizers and the `train` construct itself are all in the compiled subset.
