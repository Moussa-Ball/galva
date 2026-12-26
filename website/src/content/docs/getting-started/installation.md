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
cargo run -- check examples-planned/gpt-oss.gva

# Normalize the layout of a file
cargo run -- fmt examples/fizzbuzz.gva

# Train on the GPU — tensors are created on the device for the whole run
cargo run --release -- run --device cuda examples/train-xor.gva
```

## Where `use galva` finds the standard library

A program written anywhere — your home directory, a scratch folder — resolves
`use galva` and `use galva.nn` without any setup, because the search does not
depend on where the program lives. One standard library per program, found in
this order:

1. `GALVA_STD`, when the variable names a real directory — explicit intent wins.
2. Walking up from the program's own directory — a project's own `std/` always
   wins, which is how the repository develops the library against its examples.
3. `share/galva/std` next to the executable — the installed layout.
4. Walking up from the executable's own directory — so the binary built in
   `target/` finds the checkout's `std/` from anywhere.

## Devices: automatic, measured — explicit when it matters

`auto` is the default and the policy is measured, not guessed: the GPU when one
opens, the CPU otherwise. CUDA beats the CPU oracle on every benchmark of
record — 2x on the standing tiny-gpt workload, toy size included, and 3x at
dim-128 scale, because launch overhead is a small-model artifact while
arithmetic dominates real ones (`benches/` has the harnesses). The probe is
lazy — scalar programs never pay for it — and silent: a machine without a
working GPU simply runs on the CPU, which is the correct answer there.

`--device cpu` or `--device cuda` selects explicitly for the whole run —
training included — and a compiled binary does the same with
`GALVA_DEVICE=cuda` (or `cpu`) in its environment. The flag wins over the
environment, and the environment wins over `auto`. A tensor lives where it was
created; mixing devices in one operation is an error, never a silent transfer.

Only `auto` falls back to the CPU. If you ask for `cuda` and no GPU works, or if
`GALVA_DEVICE` holds an unknown value, the program stops and says why. A tensor
too large for GPU memory is also an error: it gives the size and tells you how to
run on the CPU.

One honest transition note: convolutions compute on the host for now — the
vision kernels are M10's work. On a GPU run they cross openly (operands copy
down, arithmetic runs bit-for-bit, results return), so vision programs are
correct everywhere and unchanged — just not yet accelerated. Training vision
at scale pins `--device cpu` until then; the op census counts every crossing,
so the cost is measured, never hidden.

## Planned: the real install

Once the first release is published, installing Galva will be a single command that places one binary — `galva` — on your path. No runtime dependencies, nothing else to install: GPU support is detected automatically when a driver is present, and the same binary runs on CPU-only machines.
