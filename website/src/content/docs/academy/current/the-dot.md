---
title: "The dot: the atom of AI"
description: Multiply pairs, add the results — the one gesture behind every neural network ever built, dissected.
---

> **Part 1 — lesson 3.** Grids with named directions. Now the operation itself — the atom this whole industry is made of.

Here is a claim that sounds impossible: virtually everything modern AI does — recognizing faces, translating languages, generating images, playing Go — reduces to one arithmetic gesture, repeated at insane scale. Learn this gesture and you hold the atom. The rest of AI is chemistry: ways of arranging it.

The gesture is the **dot product**. And it is simpler than its reputation.

## The gesture, by hand

Take two lists of three numbers. Multiply them **pair by pair**. Add the results. One number comes out:

```
inputs:  [1, 0, 2]
weights: [1, 0, 1]

1×1  +  0×0  +  2×1  =  3
```

That is the entire trick. Why does it matter? Read it as a machine: the inputs are *evidence*, the weights are *how much each piece of evidence counts*. Input 1 counts fully (weight 1), input 2 is ignored (weight 0), input 3 counts fully. The dot product is a **weighted vote** — a small decision machine. And "learning" will turn out to mean: adjusting the weights so the votes come out right.

## In Galva

```galva
dimIn = 3
dim = 2
inputs = tensor([[1, 0, 2]], axes: [batch: 1, dimIn])
w = tensor([[1, 1], [0, 2], [1, 0]], axes: [dimIn, dim])

out = inputs.dot(w, over: [dimIn])
print(out)
```

```
tensor(batch 1 × dim 2) [3.000, 1.000]
```

<div class="dissect">
<div class="dissect-row"><div class="dissect-code">inputs = tensor([[1, 0, 2]], axes: [batch: 1, dimIn])</div><div class="dissect-note">One example — a batch of one — holding three pieces of evidence. The axes are written inline with their sizes: <code>batch: 1</code> means "a direction called batch, of size 1".</div></div>
<div class="dissect-row"><div class="dissect-code">w = tensor([[1, 1], [0, 2], [1, 0]], axes: [dimIn, dim])</div><div class="dissect-note">The weights. Read its axes carefully: <em>in</em> along <code>dimIn</code>, <em>out</em> along <code>dim</code> — three votes in, two scores out. Each column is one output's way of weighing the evidence.</div></div>
<div class="dissect-row"><div class="dissect-code">inputs.dot(w, over: [dimIn])</div><div class="dissect-note">"Multiply pairs <em>along the shared direction</em> and add them." The two tensors meet on <code>dimIn</code> — both have one, sizes agree (3 and 3), so the machine is satisfied before running. The axis is consumed; <code>dim</code> survives.</div></div>
<div class="dissect-row"><div class="dissect-code">tensor(batch 1 × dim 2) [3.000, 1.000]</div><div class="dissect-note">Two scores, as promised. Verify the first by hand: 1×1 + 0×0 + 2×1 = 3 ✓. The second: 1×1 + 0×2 + 2×0 = 1 ✓. You are now doing — slowly — what a GPU does billions of times per second.</div></div>
</div>

## The atom, everywhere

Once you can see the dot product, you see it *everywhere*:

- A **neuron** is a dot product plus a threshold. (Part 3, lesson 1.)
- A **layer** is many dot products side by side — exactly what you just computed: two outputs instead of one.
- A **convolution** is the same dot product slid across an image.
- **Attention** — the heart of the transformer — is a dot product measuring how much two words *resonate* with each other.
- The largest supercomputers on Earth exist essentially to do this gesture fast, in grids of thousands by thousands.

When you hear that a model "has a trillion parameters", hear: a trillion weights, each one a little vote-strength in some dot product. Training is adjusting them. Inference is multiplying and adding. There is nothing else inside.

## Try it yourself

Change the second column of `w` to `[0, 0, 1]` and predict the output *before* running — compute it by hand, then check. This tiny exercise is the exact motion of thought an AI researcher uses when reading architecture diagrams. You are already doing the real work.

**Next: [Part 2 — one dial](/academy/learning/one-dial/). You have the atom. Now watch it learn.**
