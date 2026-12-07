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
```

## Planned: the real install

Once the first release is published, installing Galva will be a single command that places one binary — `galva` — on your path. No runtime dependencies, nothing else to install: GPU support is detected automatically when a driver is present, and the same binary runs on CPU-only machines.
