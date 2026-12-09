---
title: Roadmap and status
description: The twelve milestones of Galva, and exactly where each one stands — updated as the work lands.
---

Galva is built in twelve milestones, each with a verifiable finish line. This page states what is true today; it is updated in the same change as the work it describes.

- **Available** — finished and verifiable in the repository.
- **Being built** — in progress right now.
- **Planned** — designed, not started.

| Milestone | What it delivers | State |
|---|---|---|
| M0 | Foundations: repository, CI, this website | **Available** |
| M1 | Syntax: lexer, parser, `galva check`, `galva fmt` | **Available** |
| M2 | Checking: name resolution, types, named-axis shape checking, `none` safety | Being built |
| M3 | Reference interpreter: tensors, autodiff, real training | **Available** |
| M4 | Standard library: layers, attention, optimizers, `train` | Being built |
| M5 | Native CPU compiler | Planned |
| M6 | CUDA backend | Planned |
| M7 | Learning debugger | Planned |
| M8 | Editor tooling | Planned |
| M9 | Brain-inspired computation | Planned |
| M10 | Modalities and deployment | Planned |
| M11 | Large models across GPUs | Planned |

A machine-readable version of this status lives at [`/status.json`](/status.json) and in `ROADMAP.md` in the repository.

## What is real today — verify it yourself

```bash
git clone https://github.com/Moussa-Ball/galva.git
cd galva
cargo test --workspace    # the full suite: lexer, parser, diagnostics, tensors, autodiff
cargo run -- run examples/fibonacci.gva        # scalar programs run
cargo run -- run examples/learn-xor.gva        # a network learns XOR, end to end
sh scripts/download-mnist.sh                   # real handwritten digits
cargo run --release -- run examples/learn-mnist.gva
# step 0 loss 2.347 … test accuracy: 0.9588
cargo run --release -- run examples/tiny-gpt.gva
# a small GPT — attention, Adam — written in plain Galva, training on Shakespeare:
# step 100 loss 2.6285 … step 1800 loss 1.6884
```

**M3 means training is real.** Tensors broadcast by axis *name*, never by position. Every backward rule is verified against finite differences in the test suite. The MNIST result — 95.88% on the full 10,000-digit test set — is produced by the exact command above on the reference interpreter (CPU, f32), and the number in `examples/learn-mnist.gva` is the number that command prints.

**M4 is underway, with real evidence.** `examples/tiny-gpt.gva` is a two-layer multi-head causal-attention GPT — embeddings, attention, and the Adam optimizer itself — written entirely in Galva, no library shortcuts. It trains on tinyshakespeare with gradients verified against finite differences (a composite check of the whole attention path caught and fixed real gradient corruption through `rename`). Over 2000 steps the loss falls from 2.63 to 1.69, and the model generates text — still repetitive, because the interpreter's speed caps how much training fits in a minute-scale run, and greedy decoding amplifies it. The standard library proper has begun — `std/nn.gva` (`linear`, `rmsNorm`, `causalAttention`, `feedForward`) and `std/optim.gva` are real Galva, `examples/mlp-std.gva` trains XOR through them, and `examples/tiny-gpt.gva` is rewritten on the library: the attention mechanism now lives in `std/` where anyone can read it. Building it surfaced deep fixes: axis names in `over:` are axis positions in method calls too, Adam detaches its outputs — an undetached update made training quadratic in the number of steps — and library functions receive axis sizes explicitly since modules are truly isolated. `mseLoss` has joined the losses — `examples/learn-linear.gva` recovers y = 2x + 1 exactly — and reductions remove several axes as the spec always said. Convolutions, data sources and `train` are the remaining pieces of M4; the milestone's exit criterion itself — a small GPT training on real text and generating, all in Galva — is met.

**Honest limits, stated plainly:**

- The interpreter is a tree-walking reference implementation. It is correct, not fast — native compilation is milestones M5 and M6.
- Static checking (M2) is underway: `galva check` catches undefined names, broadcast mismatches, bad contractions and duplicate axes, follows shapes through user functions and modules, and stops a value that may be `none` from being used unchecked (E0110). Units of measure are still missing, and `none` safety does not cross function calls yet.
- The `layer`, `model`, `neuron`, `agent` and `kernel` constructs parse but do not execute yet — everything in the examples is written with plain functions and values.

Every example in `examples/` — and every Galva block in the specification — is enforced to parse cleanly by the test suite.
