---
title: "XOR: the first real network"
description: The problem one dial cannot solve — and how a committee of neurons learns what no single neuron can.
---

> **Part 2 — lesson 2.** One dial learned. Now the problem that almost killed AI in 1969 — and the idea that saved it.

## The problem

XOR — "exclusive or" — is the simplest question with a twist: given two yes/no inputs, answer yes *when they differ*. Same inputs say no; different inputs say yes.

```
(0, 0) → 0      same      → no
(0, 1) → 1      different → yes
(1, 0) → 1      different → yes
(1, 1) → 0      same      → no
```

Four examples. That is the whole dataset. A child memorizes it in a second — and yet no single dial, no single neuron, can solve it. Why not is a beautiful piece of geometry: imagine the four answers as points on a sheet of paper, two "yes" and two "no". One neuron is one straight line, yes on one side and no on the other. And here, no straight line separates yes from no — the yeses sit diagonally across the noes. Try it with a pencil. It cannot be done.

In 1969, a famous book proved this limitation and funding for neural networks collapsed for a decade. The irony: the cure was already known. If one line cannot separate the points — **use several lines, then combine them**. Not one neuron. A small *committee*.

## The committee

Here is the whole solution, and it is the full training loop of the field in twenty lines. Nothing is hidden:

```galva
w1 = randn([pixels, hidden], seed: 1) * 0.5
w2 = randn([hidden, classes], seed: 2) * 0.5
b1 = zeros([hidden])
b2 = zeros([classes])

inputs = tensor([[0, 0], [0, 1], [1, 0], [1, 1]], axes: [batch, pixels])
targets = tensor([0, 1, 1, 0], axes: [batch])

lr = 0.3
for step in 0..2000 {
  h = relu(dot(inputs, w1, over: pixels) + b1)
  logits = dot(h, w2, over: hidden) + b2
  loss = crossEntropy(logits, targets)
  loss.backward()
  w1 = w1.descend(lr)
  w2 = w2.descend(lr)
  b1 = b1.descend(lr)
  b2 = b2.descend(lr)
}

print("loss at end: {crossEntropy(dot(relu(dot(inputs, w1, over: pixels) + b1), w2, over: hidden) + b2, targets)}")
```

```
loss at end: 0.0015
```

The loss collapses from 2.10 to 0.0015 — the machine goes from nearly random to nearly perfect. Same loop as the one dial. What changed is the machine inside:

<div class="dissect">
<div class="dissect-row"><div class="dissect-code">h = relu(dot(inputs, w1, over: pixels) + b1)</div><div class="dissect-note"><strong>The committee meets.</strong> Eight neurons — <code>hidden = 8</code> — each voting on the inputs with its own weights (<code>w1</code>) plus its own bias (<code>b1</code>, a per-neuron offset, another dial). Then <code>relu</code>: negative votes become silence. Each neuron can now draw its own straight line and speak only when its side fires.</div></div>
<div class="dissect-row"><div class="dissect-code">logits = dot(h, w2, over: hidden) + b2</div><div class="dissect-note"><strong>The foreman counts.</strong> A second weighted vote combines the committee's opinions into final scores — one per class, yes or no. One layer draws lines; the next layer reads the pattern <em>of lines</em>. That is the geometric cure to XOR, happening in arithmetic.</div></div>
<div class="dissect-row"><div class="dissect-code">loss = crossEntropy(logits, targets)</div><div class="dissect-note">A better thermometer for yes/no questions. Details later — for now, it plays the same role as before: one number, how wrong we are.</div></div>
<div class="dissect-row"><div class="dissect-code">loss.backward()</div><div class="dissect-note">Same miracle, bigger machine. The backward walk now computes a gradient for <strong>every dial in the committee at once</strong> — all of w1, w2, b1, b2 — each learning which way it personally contributed to the error. This is the algorithm the whole industry runs on: <em>backpropagation</em>.</div></div>
<div class="dissect-row"><div class="dissect-code">w1 = w1.descend(lr)</div><div class="dissect-note">Every dial turns a little against its own gradient. Nobody coordinates them — and yet the committee self-organizes: some neurons become specialists in one pattern, others in another. Specialists nobody designed.</div></div>
</div>

## What just happened, honestly

Do not skim past this. You gave the machine four facts and a shape — "a committee of 8, then a foreman". You did not tell it how to solve XOR. There is no XOR logic anywhere in the program. The machine *discovered* a decision procedure that works, by turning forty-four small dials two thousand times in the direction of "hotter".

Everything since — the deep learning revolution, the last fifteen years of breakthroughs — is this exact moment, with bigger committees and more data. The famous scaling is real, but there is no second secret. This is the secret, and you now know it the way its practitioners know it: as a machine, not a story.

## Try it yourself

Set `hidden` to 1 — a committee of one — and watch the loss refuse to die. That failure is the 1969 crisis, reproduced on your machine, in the form of one number that will not fall. Then set it back to 8 and watch the rescue. Few lessons in AI are this cheap and this deep.

**Next: [anatomy of a training loop](/academy/learning/anatomy/) — the industrial version, with the standard library and a real optimizer.**
