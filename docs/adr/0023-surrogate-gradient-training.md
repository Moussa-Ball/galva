# ADR 0023 — Surrogate-gradient training of spiking networks

## Status

Accepted, 2026-12-28.

## Context

`neuron` lets a user write arbitrary dynamics in `each step`/`when` blocks.
Training needs gradients — but the spike is a Heaviside step, and the
literature's answer (surrogate-gradient BPTT, Zenke & Vogels 2021) normally
requires every neuron model to be re-derived inside the framework's autodiff.
That is the wall every existing SNN library hits: snnTorch, Norse and
SpikingJelly hard-code their neuron equations in C++/CUDA autograd ops, and a
custom model means writing an `autograd.Function`.

Galva's dynamics are syntax trees. The interpreter can differentiate *the
user's own equations* — no model taxonomy, no C++.

## Decision

- **Forward-mode dual numbers** through `each step`/`when` blocks: every state
  member is seeded in turn, giving the exact per-step Jacobian of whatever was
  written — any declaration a user can make is trainable, structurally.
- **BPTT backward sweep**: per-step Jacobians, event Jacobians and the
  surrogate argument `x = lhs − rhs` of each `when` condition are recorded
  during a forward identical in semantics to `simulate`; the adjoint sweep
  propagates δ through `J_dyn`, the event chain (in reverse), and the
  surrogate derivative of emitted spikes through delivered synapses, honoring
  the same delay quantization as the forward pass.
- **`surrogate:`** — `fastSigmoid` (default, the literature's robust winner),
  `arctan`, `triangular`, each with `beta:`/`gamma:` overrides.
- **Readout**: the output population's neurons are non-spiking integrators (a
  `neuron` without `when`); logits are read from the first declared state
  member, `readout: max` (max-over-time, Zenke's choice) or `sum`.
- **`target_rate:`/`rate_penalty:`** — firing-rate regularisation on
  non-output synapse-receiving populations, per the field's documented answer
  to dead neurons (Zenke & Vogels's own usage, Nowotny's EventProp work):
  `L_reg = ½k·(n_l − ν)²` injected at every step's surrogate.
- **`rand` in `connect` pair expressions**: a per-pair uniform draw under
  `seed:` — symmetry breaking, because identical weights cancel the upstream
  gradient exactly (`Σ_k dlogit_k = 0` for softmax, always).
- **SGD, plain**: `w −= lr·∂L/∂w` per example; no momentum, no schedule.

## Consequences

- Any user-declared neuron is trainable — the moat no framework can copy
  without an AST interpreter of its own.
- BPTT stores the full trace: O(steps × neurons × states²). The interpreter is
  the correctness oracle; EventProp-style exact adjoints and e-prop are
  documented possible backends that cannot change program meaning.
- Verified: the smooth part of the gradient against finite differences;
  learning asserted on the weights and on loss below chance; XOR learned
  end-to-end through a hidden layer with the literature's stabilisers.
