<div align="center">

# Galva

**The programming language for artificial intelligence.**
Reads like a thought. Checked before it runs. Native on every machine.

[Specification](SPEC.md) · [Roadmap](ROADMAP.md) · [Contributing](CONTRIBUTING.md)

</div>

> **Status: early development.** The language is specified in [`SPEC.md`](SPEC.md)
> and the compiler is being built milestone by milestone ([`ROADMAP.md`](ROADMAP.md)).
> Today the full grammar parses and programs really run with `galva run`: the scalar
> subset — numbers, text, lists, objects, functions, pipes, control flow — plus
> **named-axis tensors with automatic differentiation**. A small network learns XOR
> end to end in [`examples/learn-xor.gva`](examples/learn-xor.gva), replayed and
> verified in the workspace test suite. The pieces not yet built (kernels, the standard library, native
> compilation) are documented as the target design, not as existing features.

## Why Galva

Artificial intelligence should be written the way it is thought. A transformer is a simple
idea — yet today it takes hundreds of lines of reshapes, index arithmetic and device plumbing
to express one, and a shape mistake is discovered only after hours of training.

Galva is a language made only for AI:

- **Readable.** Instantly familiar to any developer. No `this`, no `new`, no semicolons,
  nothing to memorise.
- **Safe before running.** Tensor axes have names. Shapes, dtypes, units and devices are
  checked at compile time — before a single minute of computation is spent.
- **Native.** Compiled ahead of time for CPU and GPU, with whole-model optimization.
- **Debuggable learning.** Find the first NaN, watch gradient health, replay a failing step,
  and `explain` any model in plain words.
- **Complete.** Text, vision, audio, video, robotics, reinforcement learning, classical
  machine learning and spiking neurons, in one grammar.


### Native compilation

`galva build file.gva -o out` compiles to a native executable through LLVM
**18** — pinned major version, dynamically linked against the system
`libLLVM-18.so`. The compiled subset today: integers, floats, strict booleans,
arithmetic, lazy logic, `if`/`for`/`while`, recursive integer functions,
`print` — and tensors: `zeros`/`ones`/`randn`/`full` with named axes,
tensor arithmetic with scalar mixing, flowing through variables, loops and
branches with correct memory management. Programs outside the subset are
compile-time errors in plain words; the subset grows slice by slice (M5).

## A taste

```galva
use galva

model = GPT(vocab: 32000, dim: 512, layers: 8)
data  = text("corpus/*.txt") -> tokenize("bpe") -> batch(64)

train(model, data, epochs: 3, device: auto)
print(model.generate("Once upon a time"))
```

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

## Repository

| Path | Content |
|---|---|
| `SPEC.md` | The language specification |
| `crates/` | Compiler, runtime and tools |
| `std/` | Standard library, written in Galva |
| `examples/` | Runnable examples |
| `website/` | Website and documentation (English and French) |
| `docs/adr/` | Architecture Decision Records |

## Creator

Galva is created and led by [Moussa Ball](https://www.linkedin.com/in/moussa-ball/).

## License

Open source, licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT), at your option.
