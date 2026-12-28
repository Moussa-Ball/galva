<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="website/src/assets/mark-light.svg">
  <source media="(prefers-color-scheme: light)" srcset="website/src/assets/mark-instrument.svg">
  <img alt="Galva" src="website/src/assets/mark-light.svg" width="72">
</picture>

# Galva

**The programming language for artificial intelligence.**

Reads like a thought. Checked before it runs. Native on every machine.

[Specification](SPEC.md) · [Documentation](https://galva-lang.dev) · [Roadmap](ROADMAP.md) · [Contributing](CONTRIBUTING.md)

</div>

```galva
use galva.brain

brain = network(
  excitatory: LIF * 40 at grid(4, 10, spacing: 120um),
  inhibitory: LIF * 12 at grid(3, 4, spacing: 160um),
)
brain.connect(excitatory, inhibitory,
  chance: 60% * exp(-(dist / 200um) ** 2),
  weight: 4000mV, seed: 7)

rec = brain.simulate(200ms, step: 0.1ms,
  input: {excitatory: 24mV}, record: [spikes])
```

> **Status: early development, built in the open.** Milestones M0–M7 and M9 are done
> ([`ROADMAP.md`](ROADMAP.md)); M10 — modalities and deployment — is underway.
>
> **Available today:** named tensor axes checked at compile time, units of measure,
> the reference interpreter with automatic differentiation, a standard library
> written in Galva, native LLVM compilation byte-exact with the interpreter, an
> NVIDIA GPU backend, a learning debugger that localizes the first NaN to the
> step, layer and source line — and spiking neural networks: neurons declared in
> real units, geometry-aware connectivity, STDP, and surrogate-gradient training
> through the equations you write. A small GPT trains on a GTX 1650
> ([`examples/tiny-gpt.gva`](examples/tiny-gpt.gva)); a cortical microcircuit
> spikes deterministically ([`examples/neurons.gva`](examples/neurons.gva)).
>
> **Planned:** vision, audio and video modality axes, RL environments and
> `agent`, a WASM/WebGPU target, `serve`, large-model loading, multi-GPU.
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
- **Native.** Programs compile to machine code and run on CPU or GPU — byte-exact
  with the interpreter they were debugged in.
- **Debuggable learning.** Find the first NaN, watch gradient health, replay a failing step,
  and `explain` any model in plain words.
- **Complete.** Text, vision, audio, video, robotics, reinforcement learning, classical
  machine learning and spiking neurons, in one grammar.

## A taste

```galva
heads = 4
headDim = 8
tokens = 32

q = randn([heads, tokens, headDim], seed: 1)
k = randn([heads, tokens, headDim], seed: 2)
v = randn([heads, tokens, headDim], seed: 3)

scores = q.dot(k.rename(tokens, keys), over: [headDim]) / (headDim ** 0.5)
attn = softmax(scores + causalMask(tokens), over: keys)
out = attn.dot(v, over: [keys])
```

Contract `over: [headDim]`, not `axis=-1`. If the axes don't fit, the compiler
says so — in plain words, pointing at the line, before anything runs:

```text
error[E0201]: cannot contract over `headDim` — both tensors need that axis
```

## What is verified, not promised

| Claim | Evidence |
|---|---|
| Native = interpreter | every compiled example prints byte-identical output |
| A real model learns | `examples/learn-mnist.gva` reaches 95.88% test accuracy |
| GPU training works | `examples/tiny-gpt.gva` trains on CUDA, within documented tolerances of the CPU oracle |
| Physics, not folklore | LIF neurons verified against analytic spike times; STDP against Bi & Poo's exact exponential; surrogate gradients against finite differences |
| Errors are real diagnostics | every `error[EXXXX]` output above is unmodified compiler output |

Numbers in `benches/` carry their hardware and method next to them.

## Build

```bash
cargo build --release
./target/release/galva run examples/tiny-gpt.gva
./target/release/galva run examples/neurons.gva
./target/release/galva build examples/learn-mnist.gva -o mnist
```

Rust stable, LLVM 18. Linux is the verified platform; macOS and Windows are not
claimed until they are tested.

## The standard library is Galva

`std/` is written in the language it serves — layers, losses, optimizers, the
tokenizer, and `std/brain.gva`'s canonical neurons. You can read every line of
what your model calls.

## License

Apache-2.0 or MIT, at your option.
