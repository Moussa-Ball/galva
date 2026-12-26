# ADR 0022 — Spiking simulation: fixed-step, event semantics, interpreter first

2026-12-28 · decided with Moussa · implements SPEC §12

## Context

SPEC §12 writes `simulate(1s, step: 0.1ms)` — a fixed timestep — but says nothing
about what a step *means*: when inputs are summed, when events fire relative to
dynamics, what `pause` does exactly, whether spikes are continuous or discrete in
time. The academy teaches that "computation happens on events, not on a clock",
and the question of asynchronous hardware has been raised explicitly. These are
semantic decisions a compiler cannot improvise.

## Decision

### 1. Clock-driven, fixed timestep

Simulation advances in steps of `step:` duration. Within one step, in order:

1. **Input** — every neuron sums the synaptic input arriving at this step
   (spikes emitted in earlier steps whose delay has elapsed, plus external input).
2. **Dynamics** — every population's `each step dt` block runs, with `dt` bound
   to the step duration and `input` bound to the sum from phase 1.
3. **Events** — every `when` condition is evaluated; the block of each one that
   holds runs. `spike()` emits a spike *at this step's time* — it can arrive at a
   target no earlier than the next step.
4. **Record** — recorders sample the state.

The ordering is part of the language: a spike never affects its own step. This is
the discrete-time semantics every SNN framework in the literature uses
(snnTorch, Norse, Brian2's default), and it makes parallel execution — CPU threads
now, GPU later — a straightforward dense computation.

### 2. Events are real, asynchrony is hardware

A spike is an event *in the model*: a discrete instant, all-or-nothing, carrying
no amplitude. Nothing in the semantics requires asynchronous hardware, and nothing
is lost by clock-driven execution — the mathematics are identical. What fixed-step
execution does not capture is the *energy* benefit of event-driven hardware
(Loihi, SpiNNaker): on a GPU, a silent neuron still costs its FLOPs. That concerns
deployment, not correctness, and not research. A future event-driven backend can
compile the same programs to neuromorphic targets without changing the language,
because the semantics defined here are hardware-neutral.

Sparse/event-queue execution inside the fixed-step engine is a legitimate internal
optimization — invisible to the user, never a language decision.

### 3. `pause(duration)` refracts the neuron

After `pause(d)` runs inside a `when` block, the neuron's dynamics block is
skipped — it does not integrate — until `d` has elapsed. Input during the
refractory period is lost, not accumulated. This is the biological refractory
period and the standard LIF definition. Events may still fire if their condition
holds on state written outside the dynamics — the spec will say so explicitly.

### 4. Interpreter first, exactly as everywhere else

`galva-eval` is the correctness oracle. Neuron semantics are implemented there
first and verified against analytic solutions (the LIF voltage trace is exactly
solvable; the frequency–current curve is known in closed form). Compiled backends
follow, tested byte-for-byte or within documented float tolerance against the
oracle. No GPU spiking work before the oracle is green — the same discipline as
M3–M7.

## Alternatives considered

- **Event-driven simulation.** The neural simulation world (NEST) uses it for
  exact spike timing. Rejected as the *first* semantics: it forces continuous-time
  bookkeeping into the language (spike times become user-visible floats rather than
  step indices), complicates parallelism, and solves a precision problem no M9
  program has. Nothing prevents it later as an internal engine.
- **Spikes effective within their own step.** Simpler ordering, but instantaneous
  feedback loops become possible (neuron A excites B which excites A within one
  step) — physically meaningless and numerically unstable. Rejected.
- **Input accumulated during `pause`.** Some LIF variants integrate but do not
  fire. Rejected as the default: the spec example writes the canonical model, and
  variants belong in user-defined neuron dynamics — which the language makes
  writable, since dynamics are plain Galva code.

## Consequences

- SPEC §12 gains the step ordering, the refractory semantics and the spike timing
  rule written above.
- `neurons.gva` in `examples-planned/` gets its execution semantics; the milestone
  exit test is numeric, not just "it runs".
- The GPU question is settled for M9: dense fixed-step tensors, same as everything
  else in the tensor engine — spiking is not a special execution model.
