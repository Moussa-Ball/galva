---
title: Spiking neurons
description: neuron declarations, populations, networks and fixed-step simulation — brain-inspired computation with real units.
---

**In progress** — milestone M9 is being built in the open. What runs today, in the interpreter: `neuron` declarations with real units, populations, `network`, `connect` and synapses, geometric positioning with distance-dependent connectivity, STDP plasticity, and `simulate` with input injection and spike recording. What does not exist yet: surrogate-gradient training, the compiled backend — the interpreter is the correctness oracle everything else will be measured against.

## A neuron is a small machine in time

```galva
neuron LIF(tau = 20ms, rest = -65mV, threshold = -50mV) {
  voltage = rest

  each step dt {
    voltage += (rest - voltage + input) / tau * dt
  }

  when voltage >= threshold {
    spike()
    voltage = rest
    pause(2ms)
  }
}
```

The canonical models live in the standard library, in plain Galva you can read — `use galva.brain` brings in `LIF`, declared exactly like this one in `std/brain.gva`. Declaring your own is the point of the language: when your neurobiology differs, copy the library's and change it.

A `neuron` declaration has three parts, and they are exactly what they look like:

- **state** — plain member declarations (`voltage = rest`), evaluated once per neuron when a simulation starts;
- **dynamics** — the `each step dt` block, run at every timestep with `dt` bound to the step duration and `input` bound to the neuron's summed input at this step. This one is the leaky integrate-and-fire equation written in the units biology uses, and the units are real: `20ms` is a quantity the compiler checks, so `voltage + tau` never typechecks;
- **events** — `when` blocks, evaluated after the dynamics each step. `spike()` emits a spike, `pause(2ms)` is the refractory period: the dynamics are suspended for its duration and input arriving during it is lost, not accumulated.

The declaration is a type, not a cell — neurons exist only inside populations. `LIF * 800` is a population of eight hundred; `LIF(tau: 10ms)` is the same type with a parameter rebound, so different populations of one type can differ:

<!-- galva: fragment -->
```galva
brain = network(neurons: LIF * 2)
rec = brain.simulate(100ms, step: 0.1ms, input: {neurons: 20mV}, record: [spikes])
print(len(rec.spikes))
```

## Connecting populations

`network` introduces its population names in the calling scope — one declarative statement, exactly as `neuron LIF` introduces `LIF` — so wiring reads the way it is written:

<!-- galva: fragment -->
```galva
brain = network(driver: LIF * 1, target: LIF * 1)
brain.connect(driver, target, weight: 4V, delay: 1ms)
```

Every pair of neurons is considered; `chance:` (default `100%`) is the probability a synapse exists, drawn from a seeded deterministic generator — same seed, same network, every run. `weight:` is what an arriving spike contributes to the target's `input` for the step it arrives — impulse semantics. Synaptic filtering, the conductance that decays over time in real biology, is *your* model: write it in the dynamics as a state member, because the dynamics are plain Galva and the language does not pick your neurobiology for you. `delay:` is the conduction time — a spike never affects its own step, then arrives after the delay, rounded to whole steps. Connecting a population the network does not hold is an error in plain words.

## Geometry — neurons in space

Neurons can be positioned, and positions are distances in the units biology uses. Positioning is part of the population expression — `at` takes a layout:

<!-- galva: fragment -->
```galva
brain = network(
  driver: LIF * 1 at grid(1, 1, spacing: 100um),
  targets: LIF * 2 at grid(1, 2, spacing: 100um),
)
```

`grid(rows, cols, spacing:)` lays the population row-major on a rectangular grid. A grid too small for its population is an error that says so. `at` produces a positioned copy — the population value it was built from stays what it was.

Inside `connect`, the expressions for `chance:`, `weight:` and `delay:` may use `dist` — the distance between the source and target neuron of each candidate pair, evaluated per pair. This is where geometry becomes topology:

```galva
neuron LIF(tau = 20ms, rest = -65mV, threshold = -50mV) {
  voltage = rest

  each step dt {
    voltage += (rest - voltage + input) / tau * dt
  }

  when voltage >= threshold {
    spike()
    voltage = rest
    pause(2ms)
  }
}

brain = network(
  driver: LIF * 1 at grid(1, 1, spacing: 100um),
  targets: LIF * 2 at grid(1, 2, spacing: 100um),
)
brain.connect(driver, targets, weight: 4000mV * exp(-dist / 50um), seed: 1)
rec = brain.simulate(60ms, step: 0.1ms, input: {driver: 20mV}, record: [spikes])
for s in rec.spikes {
  if s.population == "targets" {
    print(s.index)
  }
}
```

The driver sits at the same position as target 0 and 100µm from target 1, where `exp(-dist/50um)` is `exp(-2)` — about 13% of the near synapse's weight. Run it: only index `0` ever fires. Nearby neurons connect densely, distant ones sparsely; `delay: dist / (1m / 2s)` makes conduction time follow the axon length. The cortical-column topology in three lines, and `dist` exists only inside these expressions — anywhere else it is an unknown name.

Two honest things to know. Using `dist` when either population is unpositioned is a runtime error naming the missing `at` — positions are runtime values, so no compile-time check can know. And a delay smaller than one step cannot be told apart from zero — both arrive at the first step after the spike, so choose `step:` small enough that the delays your model cares about span several steps.

## Plasticity — synapses that learn

`learning: stdp()` on a connection makes its synapses plastic — the pair-based spike-timing-dependent plasticity of Bi & Poo (1998), in the nearest-spike form the literature simulates. Every synapse remembers when its source and target neurons last spiked. When the target spikes after its source — causal, the source contributed — the synapse potentiates; when the source spikes after its target — anti-causal — it depresses, both by an amount that decays exponentially with the timing difference:

<!-- galva: fragment -->
```galva
brain.connect(pre, post, weight: 0.5mV, learning: stdp())
```

`stdp(tau_plus: 20ms, tau_minus: 20ms, a_plus: 1%, a_minus: 1.05%, max: 200%)` — every parameter optional, the defaults the literature's: 20ms windows and depression slightly stronger than potentiation, the ratio Song & Abbott showed is required for stable learning. Amplitudes are fractions of the synapse's *initial* weight — the rule is exact in whatever quantity your weights mean — and the weight is hard-bounded in `[0, max · w₀]`: a synapse never inverts its sign, potentiation saturates instead of exploding.

The demonstration the test suite runs: a synapse starts too weak to drive its target — one spike, one step of input, a 10mV jump where 15mV is needed. Both neurons are then driven with the source leading, so every cycle is a causal pairing. Three seconds later the probe phase drives the source alone — and the target fires. The control without `learning:` stays silent. And the arithmetic itself is verified to floating-point precision: one controlled pairing, spike times measured from the recording, the weight change compared against Bi & Poo's exponential exactly.

## Supervised training — surrogate-gradient BPTT

A spiking network can be trained by gradient descent — the standard of the literature (Zenke & Vogels 2021). The forward pass simulates true spikes; the backward pass backpropagates through time, replacing the spike's Heaviside step with a smooth surrogate derivative. What Galva does that no framework does: the gradients flow through *the dynamics you wrote* — `each step` and `when` blocks are syntax trees, differentiated exactly in dual numbers, so any neuron you can declare is trainable with no framework support.

```galva
use galva.brain

neuron Readout(tau = 10ms) {
  v = 0mV
  each step dt {
    v += (0mV - v + input) / tau * dt
  }
}

brain = network(in0: LIF * 1, in1: LIF * 1, hidden: LIF * 32, answer: Readout * 2)
brain.connect(in0, hidden, weight: 3000mV * (1.2 - rand), seed: 1)
brain.connect(in1, hidden, weight: 3000mV * (1.2 - rand), seed: 2)
brain.connect(hidden, answer, weight: 80mV * (0.4 + rand), seed: 3)

examples = [
  {input: {in0: 0mV, in1: 0mV}, class: 0},
  {input: {in0: 20mV, in1: 0mV}, class: 1},
  {input: {in0: 0mV, in1: 20mV}, class: 1},
  {input: {in0: 20mV, in1: 20mV}, class: 0},
]
train(brain, examples, output: "answer", duration: 60ms, step: 0.1ms,
      epochs: 200, lr: 0.05, readout: sum, target_rate: 8, rate_penalty: 0.01)
```

- `examples` is a list of `{input: {pop: drive}, class: k}` — the same `input` shape `simulate` takes, plus the index of the output neuron that should win.
- `output:` names the readout population. Its neurons are non-spiking leaky integrators — a `neuron` with no `when` never spikes, its voltage is the logit. Read it `readout: max` (max-over-time, Zenke's Tempotron-inspired choice) or `sum` (integral over the window); the loss is cross-entropy over the logits.
- `surrogate:` picks the smooth stand-in for the spike derivative — `fastSigmoid` (default, the literature's robust winner), `arctan`, `triangular`, each callable with `beta:`/`gamma:` to retune: `surrogate: fastSigmoid(beta: 10, gamma: 0.5)`.
- `target_rate:`/`rate_penalty:` — firing-rate regularisation, the field's documented answer to dead neurons: networks fail below a few spikes per trial and above a hundred, so spiking populations receiving synapses are pulled toward the target count. Zenke & Vogels found the failure band at 10–100 spikes; 14 Hz is cortical.
- `rand` inside `connect` pair expressions is a per-pair uniform draw in [0,1), deterministic under `seed:` — random weights, because **identical weights cannot learn**: the upstream gradient is `Σ_j w·dlogit_j` and softmax logits always sum to zero, so equal weights cancel it exactly. Mixed signs, per the fluctuation-driven initialisation literature (Rossbroich, Gygax & Zenke 2022), keep hidden neurons alive.

The demonstration the suite and this page's own program stand behind: XOR — four constant-drive patterns through a hidden layer, unlearnable by the readout alone — converges to confident classification of all four classes in a few hundred epochs. In the suite, the gradient is verified against finite differences on the smooth part, and learning is asserted on the weights themselves.

`train` updates the network's synapses in place — trained weights are the network's state afterwards, visible to the next `simulate` or `train` call. It returns `{loss}`, the last example's cross-entropy; call it in a loop to track a curriculum. Plain SGD, deterministic, honest.

## Simulation is a fixed-step clock

`simulate` advances time in steps of `step:`. Within one step, in order: input is summed, every dynamics block runs, every `when` is evaluated, recorders sample. A spike emitted in a step never affects that same step. The clock is the semantics every spiking framework in the literature uses — and it is hardware-neutral: the same program will one day compile to event-driven neuromorphic targets, because the events are in the model, not in the machine.

External input enters through `input:` — a record mapping population names to drives. A number is a constant drive injected into every neuron at every step; a tensor carrying a `time` axis is a *time-varying* drive — one element consumed per simulation step, its other axes mapped onto the neurons row-major (multiply to the population size, or 1 to broadcast). A `time` axis shorter than the run is an error naming the shortage; a network with no drive does nothing: neurons sit at rest and no spike ever leaves.

That is the bridge from every modality to spikes: `audio()` yields `[time, channels]`, `spectrogram` yields `[time, …, freq]` — pick `step:` to match the data's rate and feed the tensor straight in. The encoding itself (rate, latency, delta) stays yours to write:

<!-- galva: fragment -->
```galva
spec = spectrogram(snd, window: 256, hop: 128)   // [time, channels, freq]
rec = brain.simulate(63 * 0.128ms, step: 0.128ms,
  input: {ears: spec * 30mV}, record: [spikes])
```

`train`'s per-example `input:` accepts the same drives — a constant, or a tensor carrying a `time` axis consumed one frame per step with the same axes, sizes and errors. The drive is data, not a parameter: no gradient flows through it, each frame enters the step's trace as a constant. This closes the modality pipeline — `audio` → `spectrogram` → `train` teaches a network from real recorded signal: the suite drives two 2-channel pulse classes through a 2-neuron population and asserts both classes' evaluation loss beat ln(2).

`simulate` returns the recordings you asked for. `record: [spikes]` gathers every spike as `{time, population, index}` into `rec.spikes`, in firing order — a raster you can print, count and reason about:

<!-- galva: fragment -->
```galva
for s in rec.spikes {
  print("spike at " + str(s.time / 1ms) + "ms, neuron " + str(s.index))
}
```

Dividing a quantity by a unit yields a plain ratio — `s.time / 1ms` is the spike time in milliseconds as a number. At runtime a quantity is a plain float in SI base units: `print` shows the number, and the compile-time check has already happened.

## Verified against physics, not against itself

The test suite does not trust the simulation — it checks it against closed-form biology. A LIF neuron driven with 20mV has steady state `-45mV`, above threshold; the voltage relaxes exponentially and crosses `-50mV` after `tau·ln(4) ≈ 27.7ms`. The oracle asserts exactly three spikes in a 100ms window, near the analytic times, plus the cases that break naive implementations: below-threshold input produces zero spikes, the frequency-current curve is monotone, two neurons in a population step independently, and `LIF(tau: 10ms)` fires faster.

## What is honest to know

- `spike()` and `pause()` outside a running simulation are errors in plain words — they mean nothing without a clock.
- `when` and `each step` outside a `neuron` declaration are errors in plain words — they are the neuron's dynamics and events, not statements.
- Only the interpreter runs spiking programs today; `galva build` refuses them honestly, and the compiled backend will be measured byte-for-byte against the oracle when it lands.
