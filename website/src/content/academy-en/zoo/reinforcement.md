---
title: "Reinforcement: learning from consequences"
description: No correct answers, only outcomes — how machines learn to act, from backgammon to the fine-tuning of chat models.
part: 3
order: 10
---


## Learning without a teacher

Every machine you have built learns the same way: make a guess, compare to the *correct answer*, adjust. But consider learning to ride a bicycle. Nobody can tell you the correct angle of the handlebars at each instant — the question barely makes sense. What you get instead is cruder and more valuable: feedback on *outcomes*. Upright: good. Pavement: bad. And somehow, from this thin trickle of signal, you learn one of the hardest control problems there is.

That is reinforcement learning: a machine that **acts**, receives occasional rewards or penalties, and must figure out which of its actions deserved the credit.

## Why it is hard — the two deep problems

**Credit assignment.** You win a chess game after forty moves. Which moves won it? The brilliant sacrifice — or the opponent's blunder, or sheer luck? The reward arrives once, at the end, and must be distributed backwards across every decision. This problem has no clean solution, only clever approximations — and much of the field's craft lives here.

**Exploration versus exploitation.** The machine that only ever repeats what already worked never discovers anything better; the machine that always experiments never cashes in. Every reinforcement learner lives on this knife edge — and you will recognize it instantly as a problem from your own life, because it is not a machine problem at all. It is *the* problem of acting under uncertainty.

## Where you have already met it — without knowing

The chat models the world talks to are not trained on text alone. After learning to predict words, they go through a second training — the famous fine-tuning — in which humans (or other machines) rate their answers, and the machine is adjusted toward the answers that score well. Guess, receive a score, adjust: that is reinforcement learning, wearing a different coat. The difference between a raw text-prediction machine and a helpful assistant *is this lesson*. Meanwhile the same family of ideas learned to play Go better than any human — with no examples of human play at all, only the rules and the reward of winning.

And note the shape once more: forward, measure, adjust. The thermometer is no longer the distance to a correct answer but the goodness of an outcome — yet the organs are the same organs, and the machine still walks toward "hotter". By now you should expect nothing else.

## The zoo is complete — the map is yours

You have now met every major species: the neuron and its layers, embeddings, attention and the transformer, convolution, diffusion, memory machines, expert mixtures, spiking networks, reinforcement learners. More importantly, you hold the questions that organize them: *who votes? on what evidence? what is the bet? where does memory live? how does the reward flow?* New architectures will keep arriving — but they will arrive as combinations and variations of what you now understand. The field has no more secrets from you, only details.

**Next: [Part 4 — Mastery](/academy/mastery/design-space/). From understanding what exists to inventing what doesn't.**

## The papers behind this lesson

- **Mnih et al., "Playing Atari with deep reinforcement learning" ([arXiv:1312.5602](https://arxiv.org/abs/1312.5602), 2013)** — DQN: the first network to learn control directly from pixels, beating human players with no game-specific knowledge.
- **Sutton & Barto, "Reinforcement learning: an introduction"** — the field's own textbook, [free online at incompleteideas.net](https://incompleteideas.net/book/the-book-2nd.html). If you read one book after this academy, read this one.
