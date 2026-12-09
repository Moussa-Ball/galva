---
title: "Convolution: the sliding stencil"
description: How machines see — one small detector slid across the whole image, and the bet about the world that makes vision cheap.
part: 3
order: 4
---


## The problem with seeing

A modest photo is a grid of a million pixels. Wire it the naive way — every pixel to every neuron, transformer-style — and a single first layer needs billions of dials. But there is a deeper problem than cost: a cat in the top-left corner and the same cat in the bottom-right would have to be learned as *two unrelated things*. The machine would need to relearn "ear" at every position. Nothing in the wiring tells it that vision works the same everywhere.

But you know it does. And in 1989, Yann LeCun turned that knowledge into an architecture.

## The stencil

Imagine a small stencil — a 3×3 pattern cut into card — that you slide across a photograph. At each position you ask: *how much does what's under the stencil match the pattern?* The answer is the dot product you know — multiply pairs, add — between the stencil's numbers and the pixels beneath. Slide, measure, slide, measure. The result is a new image: not of brightness anymore, but of *matches* — a map of where that pattern appears.

That sliding dot product is a **convolution**, and the stencil is the **kernel**. One kernel with 9 weights — nine dials — replaces billions, because it is *reused* at every position. Same detector, everywhere. A cat's ear is now learned once, and detected wherever it sits.

Here is the decisive fact, and it should feel familiar: the stencils are not designed. They are **learned** — the five organs, the same loop, hotter and colder. And when researchers opened trained vision machines, the first-layer stencils had become edge detectors, almost exactly the edge detectors found in the biological visual cortex. Two independent evolutions — one biological, one digital — converged on the same solution, because edges are genuinely where vision starts. The machines discovered the same physics of seeing.

## The architecture that falls out

Convolution hands you a machine whose layers compose naturally:

```
pixels → edges → textures → parts → objects
```

Each layer is a set of learned stencils reading the layer below — the assembly line of abstraction again, but wired for the geometry of images. Add one more idea — **pooling**, shrinking the map by keeping the strongest match in each small region — and the machine gains another gift: a slightly shifted cat still lights up the same detectors. Translation tolerance, for free.

This family — CNNs — ruled vision for a decade, and most of what cameras, phones and medical scanners do today is still this: learned stencils, sliding.

## The bet, stated plainly

Every architecture is a bet about the shape of the problem. Convolution bets: *meaningful visual patterns are local, and they mean the same thing wherever they appear*. When the bet matches reality, the machine learns vastly more per example — each photo teaches the stencil at thousands of positions at once. When it doesn't — long-range relationships, language — the architecture starves. Reading a paper and asking "what is the bet?" is the expert move; you now know exactly what the question means.

It is worth knowing that transformers have lately invaded vision too, chopping images into patches and treating them as a sentence — a bet with fewer assumptions and a bigger appetite for data. The industry argument between the two bets is live, and you understand both sides.

**Next: [diffusion](/academy/zoo/diffusion/) — how machines learned to *create* images instead of judging them.**

## The papers behind this lesson

- **LeCun, Bottou, Bengio & Haffner, "Gradient-based learning applied to document recognition" (*Proceedings of the IEEE*, 1998)** — LeNet: the convolutional network that read handwritten digits for banks, and the blueprint every vision network still follows.
- **Krizhevsky, Sutskever & Hinton, "ImageNet classification with deep convolutional neural networks" (2012)** — AlexNet: the moment convolution met GPUs and big data, and deep learning went mainstream.
- **Study:** [CS231n, "Convolutional neural networks for visual recognition"](https://cs231n.github.io/convolutional-networks/) — Stanford's legendary free course notes, the reference for building intuition.
