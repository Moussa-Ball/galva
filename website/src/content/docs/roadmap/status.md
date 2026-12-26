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
| M2 | Checking: names, types, named axes, `none` safety, units, annotations — plus the wrong-program catalogue | **Available** |
| M3 | Reference interpreter: tensors, autodiff, real training | **Available** |
| M4 | Standard library: layers, attention, optimizers, `train` | Available |
| M5 | Native CPU compiler | **Available** |
| M6 | CUDA backend | **Available** |
| M7 | Learning debugger | **Available** |
| M8 | Editor tooling | Planned |
| M9 | Brain-inspired computation | **In progress** — neurons, populations, networks and fixed-step simulation run in the interpreter, verified against analytic physics; `connect`, STDP and surrogate gradients are being built |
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
cargo run --release -- run --device cpu examples/learn-mnist.gva
# step 0 loss 2.347 … test accuracy: 0.9588
cargo run --release -- run --device cpu examples/tiny-gpt.gva
# a small GPT — attention, Adam — written in plain Galva, training on Shakespeare:
# step 100 loss 2.6276 … step 2000 loss 2.0541
```

**M3 means training is real.** Tensors broadcast by axis *name*, never by position. Every backward rule is verified against finite differences in the test suite. The MNIST result — 95.88% on the full 10,000-digit test set — is produced by the exact command above on the reference interpreter (CPU, f32), and the number in `examples/learn-mnist.gva` is the number that command prints.

**M4 is done — every word of the scope line exists, tested and documented.** `Linear` and `Embedding` are library layers (train finds their members), norms and causal attention live in `std/nn.gva` in plain Galva, RoPE rotates positions with hand-verified angles, convolutions slide by axis name with gradcheck-verified gradients (`examples/learn-conv.gva` learns through one), Adam and AdamW are optimizers written in Galva itself, `mseLoss` and `crossEntropy` cover the losses, `text()`/`images()`/`batched`/`shuffled` load real data with honest errors, the tokenizer trains on your own corpus (byte-pair encoding, decode byte-exact), and `train` itself executes — `examples/train-xor.gva` learns XOR through nested library layers with exact predictions. The exit criterion was already met — a small GPT trains on tinyshakespeare and generates text, all in Galva (loss 2.63 → 2.05 over 2000 steps) — and the broadening pieces all landed since. The pieces added in this milestone first ran in the reference interpreter; all of them compile natively today, byte-exact with the interpreter.

**M5 means the compiler is real.** `galva build` compiles the same program to a native executable — layers and nested objects, closures capturing by reference across every boundary, the trainable tokenizer, convolutions differentiable natively, `train` itself — and 105 programs in the parity suite print byte-identical bytes in both engines. The fusion campaign measured itself to completion: 2.1× from kernel fusion on both engines, backward-graph overhead measured at zero, and the compiler-level tensor IR honestly sequenced to M11 where it belongs (ADR 0016).

**M6 means the GPU is real.** tiny-gpt trains end-to-end on CUDA — per-op parity with the CPU oracle within documented tolerances, within-device determinism byte-exact across days and engines. CUDA beats the CPU oracle 2× on the standing benchmark and 3× at dim-128 scale, widening with the model (`benches/device-times.sh`, `benches/scaling.sh`); the fused Adam primitive cut device wall time a further 21% (`benches/adam-fusion.sh`). `auto` picks the GPU when one works and the CPU otherwise — a device requested by name is honored or fails with the reason, and running out of GPU memory is an error, never a crash. Honest limit: convolutions still compute on the CPU in a GPU run — CUDA convolution kernels are M10 work.

**M7 is done — the learning debugger is real.** `watch` is on by default in the interpreter: the first NaN or Inf is localized with the step, the layer and the source line, in forward and backward, on CPU and GPU alike. The sentinels — exploding gradients, dead units, router collapse — warn with their thresholds disclosed while healthy training stays silent. `galva explain` prints a model's anatomy, and `galva debug` replays a fault deterministically with the autopsy of what its inputs were made of. The measured cost is published honestly in the docs: CPU +22%, CUDA +9.5% — the scan is fused into the kernels themselves.

**Honest limits, stated plainly:**

- The interpreter is a tree-walking reference implementation. It favors clarity over speed. `galva build` compiles the same program to native code.
- Static checking (M2) is done: `galva check` verifies names, types, named-axis shapes, `none` safety, units of measure and type annotations before anything runs, with zero false positives on every runnable example. A catalogue of wrong programs (`tests/wrong/`) pins every diagnostic a user can meet end to end, each documented in these pages. Known limits, honestly: optional types do not cross *unannotated* calls, dtype checking waits on dtype tracking in the compiler, and units are checked at compile time, evaluating at runtime as plain SI-base floats since the first slice of M9.
- `neuron`, `agent` and `kernel` parse but do not run yet. Programs written against the target design live in `examples-planned/`, apart from the runnable ones.
- Convolutions compute on the CPU even in a GPU run; CUDA convolution kernels are M10 work.

Every example in `examples/` is checked and compiled by the test suite.
