<div align="center">

# Galva

**The programming language for artificial intelligence.**
Reads like a thought. Checked before it runs. Native on every machine.

[Specification](SPEC.md) · [Roadmap](ROADMAP.md) · [Contributing](CONTRIBUTING.md)

</div>

> **Status: early development.** Galva is built milestone by milestone
> ([`ROADMAP.md`](ROADMAP.md)); milestones M0 to M6 are done.
>
> **Available today:** the checker (names, types, named axes, units), the reference
> interpreter with automatic differentiation, a standard library for networks and
> training written in Galva, native compilation through LLVM, and an NVIDIA GPU backend.
> A small GPT trains on a GTX 1650 ([`examples/tiny-gpt.gva`](examples/tiny-gpt.gva)).
>
> **Planned:** the learning debugger, editor tooling, spiking neurons, vision and audio
> libraries, robotics, serving, hand-written kernels, and large-model loading.
> [`SPEC.md`](SPEC.md) describes the whole language, including these parts.

## Why Galva

Artificial intelligence should be written the way it is thought. A transformer is a simple
idea — yet today it takes hundreds of lines of reshapes, index arithmetic and device plumbing
to express one, and a shape mistake is discovered only after hours of training.

Galva is a language made only for AI:

- **Readable.** Instantly familiar to any developer. No `this`, no `new`, no semicolons,
  nothing to memorise.
- **Safe before running.** Tensor axes have names. Shapes, dtypes, units and devices are
  checked at compile time — before a single minute of computation is spent.
- **Native.** Programs compile to machine code and run on CPU or GPU.
- **Debuggable learning.** Find the first NaN, watch gradient health, replay a failing step,
  and `explain` any model in plain words.
- **Complete.** Text, vision, audio, video, robotics, reinforcement learning, classical
  machine learning and spiking neurons, in one grammar.


## Run it

Building from source needs Rust (pinned in `rust-toolchain.toml`) and LLVM **18**, one
pinned major version, linked dynamically (`libLLVM-18.so`).

```bash
cargo build --release
cargo build --release -p galva-runtime-native

./target/release/galva run examples/learn-xor.gva
./target/release/galva build examples/learn-xor.gva -o learn-xor
./learn-xor
```

Compiled programs print byte for byte what the interpreter prints, and the test suite
checks it. A construct the native compiler does not support yet is refused at build time
with error `E0301`; the program still runs with `galva run`.

Tensors are created on the GPU when one works, otherwise on the CPU. Choose explicitly
with `galva run --device cpu|cuda`, or `GALVA_DEVICE=cpu|cuda` for a compiled program.

## Where it is going

The two samples below show the target design. They parse today but do not run yet.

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
| `examples-planned/` | Target-design programs that do not run yet |
| `website/` | Website and documentation (English and French) |
| `docs/adr/` | Architecture Decision Records |

## Creator

Galva is created and led by [Moussa Ball](https://www.linkedin.com/in/moussa-ball/).

## License

Open source, licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT), at your option.
