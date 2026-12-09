---
title: "Memory: recurrence and state"
description: The machines that read in order, carrying a compressed memory forward — why attention dethroned them, and why they're coming back.
---

> **Part 3 — lesson 8.** Attention reads everything at once. But there is an older, more natural way to read — and its story is not over.

## The way you actually read

You do not read a sentence the way attention does — every word staring at every word. You read left to right, one word at a time, and you *carry something forward*: a running sense of what has been said. When "it" arrives, you do not re-examine every earlier word. You consult your running memory, and the answer is just there.

That is the idea of the **recurrent** machine: read one word, update the memory, read the next, update again. The memory is a grid of numbers — a compressed summary of everything read so far — and at each step the machine computes:

```
new memory = combine(old memory, this word)
```

"Combine" is the usual machinery — dot products, a firing rule — and the same weight grids are reused at every step. One small machine, applied over and over, walking the sentence.

## The flaw — and the dethroning

The memory is fixed-size. And a fixed-size summary of a long text is a bottleneck: by the end of a paragraph, the beginning has been compressed away. Worse, remember the backward walk — the training signal must travel back through every step, one at a time, degrading at each. Long texts were nearly untrainable. In 2017 attention cut through both problems at once: let every word consult every word *directly*, all in parallel, no compression bottleneck, short paths for the backward walk. The transformer was born, and recurrence was declared dead.

But reports of its death were exaggerated.

## Why the species survives

Watch what attention costs: every word consults every word, so a text twice as long costs four times as much. Read a million words and the bill is a trillion pairs. For very long sequences — hour-long audio, entire genomes, a robot's week of experience — that cost is a wall. And so the industry has spent the last years engineering a comeback: machines that carry state forward like the old recurrent ones, but with carefully designed memory updates that train well — the "state-space" family you will meet in the wild under names like Mamba.

The lesson is not which species wins. The lesson is that **the two architectures are two answers to the same question** — how do words relate across distance? — with opposite strengths: attention pays more compute for richer relationships, recurrence compresses for cheapness. Reading research news with this frame, you will never be lost again: each new architecture is a new point on that trade-off, and the interesting ones say *why*.

**Next: [mixture of experts](/academy/zoo/experts/) — how the biggest machines stay affordable: a hospital of specialists with a triage desk.**
