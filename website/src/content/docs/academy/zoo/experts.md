---
title: Mixture of experts
description: A hospital of specialist networks with a learned triage desk — the trick that lets models grow huge without growing slow.
---

> **Part 3 — lesson 9.** Bigger machines learn more — but bigger machines cost more to run. Or do they? The cleverest economic trick in the zoo.

## The hospital

Walk into a hospital with chest pain and you do not consult every doctor in the building. The triage nurse glances at you, makes a fast judgment, and sends you to the cardiologist. The dermatologist and the neurologist never hear about your visit — yet their expertise exists, ready, for the patients who need it. The hospital's total knowledge is vast; the cost of your visit is small. **Capacity and cost have been decoupled.**

Mixture of experts is exactly this, inside a transformer. Take one feed-forward committee — the private-reflection machine inside each block — and replace it with, say, eight copies. Eight committees, all different, all trainable. Then add one small extra machine: the **router**, a tiny weighted vote that looks at the incoming word and picks — typically — the one or two committees most suited to it. The word visits only those. The others sleep through it.

## Why this is a revolution in the economics of AI

The machine now has eight times the dials in that layer — eight times the *capacity to store knowledge* — but each word only pays for one or two committees. The bill stays nearly flat. Scale the trick and you get the machines behind several of today's strongest models: hundreds of billions of dials, only a fraction awake for any given word.

And then training does something nobody programmed: the committees *specialize*. Inspect a trained mixture and you find an expert that fires on punctuation, another for numbers, another for scientific vocabulary — a division of labor that crystallized out of hotter-and-colder alone, because specialization is genuinely the efficient solution. The router learned triage; the experts learned their wards. Not designed. Discovered.

## The price, honestly

Nothing is free, and mastery is knowing the price. All experts must fit in memory even when asleep — the hospital pays rent for every doctor. The router's decisions are hard switches in a machine that learns through smooth slopes, so training it has real subtleties (how do you keep it from sending everyone to the same popular expert? the answer is a small extra loss term rewarding balance — another dial turned toward hotter). And distributing experts across many machines is genuine engineering. The idea is simple; the art is real. That combination — a one-line idea, a career of refinement — is a fair description of half the breakthroughs in this field.

**Next: [spiking networks](/academy/zoo/spiking/) — the species that copies the brain most closely, and the future it hints at.**
