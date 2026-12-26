---
title: Spiking neurons
description: neuron declarations, populations, networks and fixed-step simulation — brain-inspired computation with real units.
---

**In progress** — milestone M9 is being built in the open. What runs today, in the interpreter: `neuron` declarations with real units, populations, `network`, `connect` and synapses, and `simulate` with input injection and spike recording. What does not exist yet: STDP, surrogate-gradient training, positioned populations and distance-dependent connectivity, the compiled backend — the interpreter is the correctness oracle everything else will be measured against.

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

## Simulation is a fixed-step clock

`simulate` advances time in steps of `step:`. Within one step, in order: input is summed, every dynamics block runs, every `when` is evaluated, recorders sample. A spike emitted in a step never affects that same step. The clock is the semantics every spiking framework in the literature uses — and it is hardware-neutral: the same program will one day compile to event-driven neuromorphic targets, because the events are in the model, not in the machine.

External input enters through `input:` — a record mapping population names to the constant drive injected into every neuron of that population at every step. A network with no drive does nothing: neurons sit at rest and no spike ever leaves.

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
