---
title: "Diffusion: sculpting noise"
description: The machine behind image generation — learning to remove noise one careful pass at a time, and why creation is just erosion in reverse.
part: 3
order: 7
---


## The backwards question

Every machine so far has been a judge: image in, answer out. But the machines that dominate the public imagination do the opposite — words in, *image out*. For years this seemed impossible. Generation means producing a million pixels that hang together as one coherent thing. Where do you even begin?

The answer, when it came, was sideways. Do not learn to create images. **Learn to un-destroy them.**

## The sculpture in the noise

Take a photograph and add a little static — a dusting of random numbers on every pixel. The cat is still there, slightly grainy. Add more. And more. A hundred steps later the image is pure noise — static, nothing. This direction is easy; destruction needs no skill.

Now the audacious move: train a machine to walk *backwards*. Show it a noisy image and ask: what did it look like one step earlier — with slightly *less* noise? That is a small, learnable question. The machine does not need to invent a cat; it only needs to see the cat-shaped hint inside the noise and nudge the pixels slightly toward it. Remove one percent of noise. That is a job a neural network can learn — and it is the five organs again: forward, error, loss, backward, step, on millions of slightly-noisy images.

Then comes the magic. Start from *pure noise* — television static, nothing at all. Ask the machine to remove one step of noise. It peers into the static and finds the faintest hints of structure — because textures of noise, statistically, rhyme with textures of images. Then again. And again. A hundred gentle passes, each one removing almost nothing — and a photograph-quality image condenses out of the static, the way a sculpture is said to be inside the marble, waiting for everything that is not it to be removed.

That is diffusion. The images that astonished the world were not drawn. They were **eroded into existence**.

## Why this lesson matters beyond images

Notice the shape of the trick, because it generalizes far beyond pictures. When a problem is too big to solve in one leap — and generation is the extreme case — *decompose it into a sequence of small, learnable steps, and let iteration do the work*. The machine never needs to solve the whole problem. It needs to be right once per step, a hundred times in a row.

You will meet this shape again: in how language models write (one word at a time, never the whole sentence), in how robots plan, in how scientists generate molecules. Iterated refinement is one of the deepest patterns in modern AI — arguably *the* deep pattern — and diffusion is its purest form.

Worth knowing, too, where this lives in Galva's own heart: the hero animation on this very website shows an image condensing out of noise. The real machines do it with transformers or convolutional networks inside — you know both species now. Arrangements, again. Always arrangements of the same few organs.

**Next: [memory](/academy/zoo/memory/) — the species attention replaced, and why it is not extinct.**

## The papers behind this lesson

- **Ho, Jain & Abbeel, "Denoising diffusion probabilistic models" ([arXiv:2006.11239](https://arxiv.org/abs/2006.11239), 2020)** — the paper that made diffusion practical: train a network to remove a little noise, repeat, and pure noise becomes a photograph. Every image generator you know descends from it.
- **Read:** [Lilian Weng, "What are diffusion models?"](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/) — the definitive mathematical walkthrough, generous with intuition.
