---
title: "Spiking networks: the brain itself"
description: Neurons that fire in time, like real ones — the most efficient computing substrate known, and why AI hasn't caught up with biology yet.
part: 3
order: 11
---


## The lie you haven't noticed

Every neuron you have met outputs a *number*: 2.7, 0.15, continuously valued, updated all the time. But your brain contains no such thing. A real neuron fires — or does not. A spike: a millisecond pulse of voltage, all-or-nothing, an event in *time*. Everything you have ever thought was carried by spikes. The continuous neuron is an abstraction — a brilliant, useful lie.

Why does the truth matter? **Energy.** Your brain — a machine that writes symphonies, navigates cities, does science — runs on about 20 watts. Dim light bulb. A data center training a large model draws megawatts: a small town, to do less. The brain is roughly a million times more efficient, and much of the difference is in the spikes. A spiking machine does nothing — consumes nothing — until a spike arrives. Computation happens on events, not on a clock. Nature spent half a billion years optimizing exactly this.

## How the machine works

A spiking neuron is a small leaky bucket. Incoming spikes each add a little charge; the charge constantly leaks away. If the charge ever crosses a threshold — the neuron fires its own spike, and empties. Three consequences, each profound:

- **Timing is information.** Two inputs arriving together can push the bucket over the threshold when either alone could not. The neuron is a detector of *coincidence* — a computation continuous neurons cannot express.
- **Memory is intrinsic.** The bucket's charge *is* a memory of recent spikes — state, without any extra machinery. Recurrence falls out of physics rather than architecture.
- **Silence is free.** Most neurons are quiet most of the time, and quiet costs nothing.

Learning in such machines is harder — a spike is a hard step, and hard steps give no gradient, the hotter-and-colder problem in its purest form. But the field has found ways around (soft approximations during training; local rules inspired by real synapses, like STDP — strengthen the wires that fire together, an idea traceable to 1949). It is early, but it is real: prototype spiking chips already run vision workloads on milliwatts.

## Why Galva cares

Galvani's frog, at last. The language is named for the moment electricity was discovered inside living tissue — and its roadmap includes spiking neurons as first-class citizens: `neuron` declarations with real units (`20ms`, `-65mV`), because a language built for AI should be able to say what the brain actually does, in the units biology uses. That part is being built right now — units are already checked at compile time and run as plain SI-base floats; the simulation constructs themselves are the milestone in progress. When it lands, the zoo's strangest species will be writable in the same language as all the others. One grammar, from GPT to a small cortex — that was the promise on the landing page, and now you know what it means.

**Next: [reinforcement](/academy/zoo/reinforcement/) — learning without answers, from consequences alone.**

## The papers behind this lesson

- **Maass, "Networks of spiking neurons: the third generation of neural network models" (*Neural Computation*, 1997)** — the founding argument: spike timing carries information that firing rates cannot, at a fraction of the energy.
- **Davies et al., "Loihi: a neuromorphic manycore processor with on-chip learning" (2018)** — Intel's neuromorphic chip: the hardware evidence that the spiking bet is being taken seriously.
