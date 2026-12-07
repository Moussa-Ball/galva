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
| M0 | Project foundations, repository, website | Being built |
| M1 | Lexer and parser for the full grammar | **Available** |
| M2 | Name resolution and type checking | Planned |
| M3 | Interpreter for a first runnable subset | Being built |
| M4 | Automatic differentiation | Planned |
| M5 | Native CPU backend | Planned |
| M6 | CUDA backend | Planned |
| M7 | Training loops and optimizers | Planned |
| M8 | Standard library: layers, data, text | Planned |
| M9 | The debugging experience | Planned |
| M10 | Serving and deployment | Planned |
| M11 | GPT-OSS scale-up across GPUs | Planned |

A machine-readable version of this status lives at [`/status.json`](/status.json) and in `ROADMAP.md` in the repository.

## M1 is real — verify it yourself

```bash
git clone https://github.com/Moussa-Ball/galva.git
cd galva
cargo test --workspace    # the full suite: lexer, parser, diagnostics, interpreter, examples
cargo run -- run examples/fibonacci.gva   # yes, it actually runs
```

Every example in `examples/` — and every Galva block in the specification — is enforced to parse cleanly by the test suite.
