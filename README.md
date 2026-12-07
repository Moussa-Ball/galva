<div align="center">

# Galva

**The programming language for artificial intelligence.**
Readable like JavaScript. Checked before it runs. Native on CPU and GPU.

[Specification](SPEC.md) · [Roadmap](ROADMAP.md) · [Contributing](CONTRIBUTING.md)

</div>

> **Status: design stage.** Galva is not usable yet. The language is specified in
> [`SPEC.md`](SPEC.md) and the compiler is being built milestone by milestone
> ([`ROADMAP.md`](ROADMAP.md)). Everything below describes the target design.

## Why Galva

Modern AI is built on frameworks that were never designed to be read. A transformer that fits
on one page as an idea becomes hundreds of lines of reshapes, index arithmetic and device
plumbing, and shape errors appear only after hours of training.

Galva is a language made only for AI:

- **Readable.** Familiar to any web developer, simpler than JavaScript. No `this`, no `new`,
  no semicolons, no `view(-1, …)`.
- **Safe before running.** Tensor axes have names. Shapes, dtypes, units and devices are
  checked at compile time.
- **Native.** Compiled to native code for CPU (LLVM) and GPU (CUDA first), with
  whole-model optimization.
- **Debuggable learning.** Find the first NaN, watch gradient health, replay a failing step,
  and `explain` any model in plain English.
- **Complete.** Text, vision, audio, video, robotics, reinforcement learning, classical
  machine learning and spiking neurons, in one grammar.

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
| `crates/` | Compiler, runtime and tools, written in Rust |
| `std/` | Standard library, written in Galva |
| `examples/` | Runnable examples |
| `website/` | Website and documentation (English and French) |
| `docs/adr/` | Architecture Decision Records |

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT), at your option.
