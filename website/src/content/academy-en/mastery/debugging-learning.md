---
title: Debugging learning
description: When the loss won't fall — the systematic craft of finding why, the skill that separates practitioners from spectators.
part: 4
order: 3
---


Here is a scene from every AI lab on Earth, repeated daily: a training run, hours of compute, and the loss refuses to fall. The code compiles. No error message. Just a number that sits there, indifferent. Debugging learning is nothing like debugging ordinary programs — the machine does not crash, it *underperforms*, and the causes are invisible unless you know where to look. This is the craft. It is learnable, and it has a method: follow the organs, in order.

## The differential diagnosis

**The loss does not move at all — not even noise.** Suspect the plumbing first. Is the backward walk connected? Are the dials actually being updated, or updated copies discarded? (In the XOR lesson the updated tensors must be reassigned — forget it, and the machine trains perfectly well except nothing changes. This exact bug costs practitioners hours weekly.) Can the machine even represent the answer? — remember the committee of one.

**The loss falls, then explodes.** The steps are too big. The blindfolded hiker leaps over the valley, lands higher, leaps back harder, oscillates to infinity. Halve the learning rate — the single most-tested knob in all of AI, and usually the first one to touch. You did this experiment yourself in Part 2, on purpose. Most people first do it by accident.

**The loss falls and stalls, far above zero.** The machine may be too small for the problem, or the thermometer may not match the task, or — most often — the data does not contain the answer. No architecture extracts what is not there. Before touching the machine, look at the data with your own eyes. Always.

**The loss falls beautifully — and the machine is useless in the real world.** It memorized. Training loss and real-world performance divorced, and nobody told you. This is the quiet catastrophe of the field, and the answer is always the same trio: more data, less capacity, or a machine forced to work harder for its answers. (A separate, deeper lesson: never measure your machine on the data it trained on. Keep some aside, forever untouched, or every measurement you make is a lie you tell yourself.)

## The principles underneath

**Make it small enough to fit in your head.** When a big machine fails, shrink it — fewer layers, a fragment of data — until it either works or fails clearly. Every minute spent scaling down saves an hour of guessing at scale. The tiny machines of this academy were not a simplification for beginners. They are what professionals use to think with.

**Change one thing at a time.** Change two knobs and the result teaches you nothing. This is the scientific method, but it needs repeating because frustration makes everyone violate it.

**Watch the numbers, not the vibes.** The loss curve, the size of the gradients, the size of the weight updates — a trained eye reads these like a physician reads vitals. Fever has a shape; so does health. Galva is built directly on this — `watch` localizes the first NaN with the step, the layer and the source line, sentinels warn on exploding gradients and dead units while healthy training stays silent, and `galva debug` replays a fault deterministically — because the field's experience is uniform: the teams who measure win.

## Try it yourself — the graduation exercise

Take the XOR program and inject bugs on purpose: a learning rate of 5, a committee of one, the reassignment of `w1` deleted. Predict what the loss will do in each case — *in writing, before running*. Then run — and read what `watch` tells you about each injected fault. Then try `galva explain` on the healthy model and compare the anatomy with what you expected. When your predictions start coming true, you are no longer reading about AI. You are practicing it.

**Next: [inventing an architecture](/academy/mastery/inventing/) — the final lesson.**
