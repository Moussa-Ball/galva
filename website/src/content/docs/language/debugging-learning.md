---
title: Debugging learning
description: watch is on by default — first NaN localization, gradient health, dead units, router collapse, explain, and deterministic replay.
---

**Available** in the reference interpreter — the debugger is a terminal instrument, on by default while you train. Compiled binaries carry no debugger yet; the interpreter is where learning is debugged.

## The promise, in one sentence

When training goes wrong, Galva tells you **which step, which layer, which line** — and in replay, **what the inputs were made of** — instead of leaving you with a cascade of NaNs and a guess.

## watch: the first non-finite value, localized

`watch` is on by default. Every tensor the engine produces is scanned where it is born, and the first NaN or Inf stops the run with one root cause in plain words:

<!-- galva: run-error E0300 -->
```galva
layer Exploder(dim) {
  w = randn([dimIn: 3, dim: 3], seed: 1)
  run(x) {
    y = x.dot(w, over: [dimIn])
    return exp(y * 100.0)
  }
}
net = Exploder(3)
x = tensor([1.0, 2.0, 3.0], axes: [dimIn: 3])
z = net(x)
```

```text
error[E0300]: watch: first non-finite values in forward — step 0, produced by `exp` in layer `Exploder`: 2 +Inf out of 3 values — its inputs were finite, this operation created them
replay this step: galva debug exploder.gva
  --> exploder.gva:5:12
   |
 5 |     return exp(y * 100.0)
   |            ^^^^^^^^^^^^^^
```

In backward, the report names the forward operation whose rule produced the values — a `sqrt` whose gradient diverged is reported as `sqrt`. On GPU the scan runs on the device, fused into the generated kernels: detection lands at the step boundary instead of instantly — never more than a step late — but the report is identical in identity, same operation, same counts, same frame, on both devices.

## The sentinels: evidence, not certainty

Statistics are warnings — the run continues, and every report discloses its own threshold:

- **Exploding gradients** — after each backward, the norm of every named parameter gradient. Beyond both an absolute floor (1e4) and a large multiple (100×) of its own running median, once per parameter:

  ```text
  watch: exploding gradient — step 9, `w` (1 elements): norm 3.937e5, 243× its running median 1.620e3.
  ```
- **Dead units** — a `relu` output exactly all-zero for **10 consecutive steps** cannot fire again: the gradient there is exactly zero forever.
- **Router collapse** — a softmax saturated near one-hot (mean row sum-of-squares ≥ 0.99) for **10 consecutive steps**: one expert takes everything, the others never train.

Healthy training stays silent on all three — the injected-fault suite proves both directions.

## galva explain: the anatomy of a model

```console
$ galva explain examples/train-xor.gva
m — XorNet — 33 parameters
├─ first — Hidden — 24
│  └─ lin — Linear — 24
│     ├─ w [dimIn=2, dim=8] — 16
│     └─ b [dim=8] — 8
└─ second — Linear — 9
   ├─ w [dimIn=8, dim=1] — 8
   └─ b [dim=1] — 1
```

Construction runs — shapes are real, not declared — and `train` is a no-op, because the anatomy is about structure, not training. For the same reason the program's own `print` output is silenced: execution is partial by design, so anything printed would describe a run that did not happen. The counting traversal is exactly `train`'s own: what explain counts is what training moves.

## galva debug: deterministic replay

Execution in Galva is deterministic — same seed, same data, same device, same bits. So the replay needs no capture machinery: `galva debug` re-runs your program with full instrumentation, the same fault fires at the same step, and the report grows the autopsy:

```text
inputs at the fault:
  input 0 — produced by `mul` [dim=3]: all finite, min -6.494212, max 157.38986, mean 93.7717
```

You read that the input reached 157, and you know why `exp` overflowed. That is the point of the debugger: the answer is read, not guessed. Every sentinel report ends with the exact replay line for the program being run.

## Levels and cost, measured

| Level | Behaviour | Cost |
|---|---|---|
| `watch` (default) | scan fused into production, gradient norms per step, sentinels | CPU +22%, CUDA +9.5% — measured, `benches/watch-cost.sh` |
| `off` | `--debug off` or `GALVA_DEBUG=off` — the counting code is not even generated | none |
| `replay` | `galva debug` — everything watch does, plus the inputs' autopsy at the fault | paid only when debugging |

The cost numbers are published in ADR 0018 with their analysis — they are honest measurements on the hardware of record, not aspirations, and the remaining consolidation is documented there rather than hidden.
