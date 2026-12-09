---
title: The design space
description: Every architecture is a point in a space of choices — the map that lets you place any paper you will ever read.
---

> **Part 4 — lesson 1.** The zoo is yours. Now the meta-lesson: the shape of the space the zoo lives in.

Open any research paper announcing a new architecture and it will sound unprecedented. It almost never is. Underneath the acronyms, every architecture is a point in a space of a few recurring choices — and once you hold the axes of that space, you can place anything new in minutes. These are the axes.

## The seven questions

**1. What is the input's shape?** A fixed-size vector, a sequence, a grid, a graph, a stream of events. Everything downstream is constrained by this answer. Pixels made convolution natural; sentences made attention natural. When a new domain appears — proteins, meshes, point clouds — the first paper is always someone finding its shape.

**2. Who votes on what?** The connectivity. Everything-connected-to-everything (attention), local-only (convolution), sequential-only (recurrence), routed (experts). Connectivity is a bet about where relationships live, and it sets both the machine's power and its cost.

**3. Where does memory live?** Nowhere (each input independent), in a carried state (recurrence), in a growing context (attention), in learned long-term weights (all of them, always). Time is the hardest dimension, and every architecture answers it differently.

**4. What is the thermometer?** The loss. Distance from correct answers, rewards from consequences, the noise-removal game of diffusion. What the machine is asked to be good at decides what it becomes good at — a fact with consequences far beyond engineering, when the thermometer is "engagement" or "user satisfaction".

**5. How does the machine stop itself from memorizing?** A machine with enough dials can memorize any dataset perfectly while learning nothing. The entire craft of generalization — data quantity, weight decay, dropout, architecture size — lives in this question. The best machine is not the one with the most capacity, but the one whose capacity is best spent.

**6. What are the units of scale?** Width, depth, heads, experts, context length, data. When you hear that a result "scales", ask along which of these axes, and at what cost in the others. Scaling laws are nothing more than measurements along these axes, published.

**7. What does the machine owe the hardware?** Attention won partly because GPUs love it. Convolution won partly because it fits memory. The history of architectures is co-written by the machines they run on — and the coming architectures (spiking, state-space) are bets on *future* hardware. A paper is never just about math.

## Using the map

Take the transformer: sequence input, everyone-votes-everyone connectivity, memory in context, prediction thermometer, scale in depth-width-data, hardware-aligned. Take a spiking network: event input, local connectivity, memory in charge, timing-is-information. Take diffusion: not an architecture at all, mostly a *thermometer* — a clever answer to question 4, portable across connectivities. You see? Everything finds its place, and the gaps in the map are where new things can be invented. Question 7, especially, is wide open.

**Next: [debugging learning](/academy/mastery/debugging-learning/) — the craft skill that separates practitioners from readers.**
