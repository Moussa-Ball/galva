---
title: Installation
description: How to install the Galva toolchain — once the first release is published.
---

:::caution[Not yet available]
There is no installable release of Galva yet. This page describes how installation **will** work, and how to build the compiler from source if you want to follow the development.
:::

## Building from source today

The compiler is a workspace of Rust crates. With a Rust toolchain installed:

```bash
git clone https://github.com/Moussa-Ball/galva.git
cd galva
cargo build
```

The pinned toolchain in `rust-toolchain.toml` is installed automatically on the first build.

What you can do with it today:

```bash
# Run a program — scalars and tensors execute today
cargo run -- run examples/fibonacci.gva

# Parse a file and report every problem, explained in plain sentences
cargo run -- check examples/gpt-oss.gva

# Normalize the layout of a file
cargo run -- fmt examples/fizzbuzz.gva

# Train on the GPU — tensors are created on the device for the whole run
cargo run --release -- run --device cuda examples/train-xor.gva
```

## Devices: explicit today, automatic when measured

The CPU is the default device during the CUDA transition. `--device cuda` moves
tensor creation onto the GPU for the whole run — training included — and a
compiled binary does the same with `GALVA_DEVICE=cuda` in its environment.
A tensor lives where it was created; mixing devices in one operation is an
error, never a silent transfer. The honest measurement, made on the project's
own example and reproducible in `benches/`: on the standing tiny-gpt workload
CUDA is now about **2x faster** than the CPU on the dev machine's GTX 1650 —
and the gap widens with size (4.9x at dim 128), because launch overhead is a
small-model artifact while arithmetic dominates real ones. The default device
stays the CPU for now — a conservative choice while the automatic policy is
designed — but for any serious training run, `--device cuda` is the measured
recommendation.

## Planned: the real install

Once the first release is published, installing Galva will be a single command that places one binary — `galva` — on your path. No runtime dependencies, nothing else to install: GPU support is detected automatically when a driver is present, and the same binary runs on CPU-only machines.
