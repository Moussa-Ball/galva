---
title: Labeled boxes
description: Variables — how a program remembers a value under a name, and why names are the beginning of all abstraction.
---

> **Part 0 — lesson 2.** You know what a program is. Now: how does a program *remember*?

A machine shop has hundreds of parts, but the machinist does not carry them all at once. Parts sit in boxes, each box carries a label, and the machinist asks for parts *by name*. The label is not the part. The label is how you reach the part.

A **variable** is exactly that: a box with a name on it, holding a value.

```galva
volts = 9
print(volts)

volts = 12
print(volts)

battery = 9
count = 4
total = battery * count
print(total)

print("{count} batteries of {battery} volts give {total} volts")
```

```
9
12
36
4 batteries of 9 volts give 36 volts
```

## Dissecting it

<div class="dissect">
<div class="dissect-row"><div class="dissect-code">volts = 9</div><div class="dissect-note">The order reads right to left in spirit: take the value <code>9</code>, put it in a box, write <code>volts</code> on the label. <code>=</code> does not mean "equals" here — it means <em>store</em>.</div></div>
<div class="dissect-row"><div class="dissect-code">print(volts)</div><div class="dissect-note">No quotes: <code>volts</code> is not text, it is a name. The machine walks to the shelf, opens the box labeled <code>volts</code>, and shows what is inside: <code>9</code>.</div></div>
<div class="dissect-row"><div class="dissect-code">volts = 12</div><div class="dissect-note">Same box, new contents. The old value is gone — a box holds one thing at a time. This is why programmers say <em>assignment</em>, not equality.</div></div>
<div class="dissect-row"><div class="dissect-code">total = battery * count</div><div class="dissect-note">Boxes can be filled from other boxes. The machine opens <code>battery</code> (9) and <code>count</code> (4), multiplies, and stores 36 — all in one gesture.</div></div>
<div class="dissect-row"><div class="dissect-code">"...give {total} volts"</div><div class="dissect-note">The braces are a hole cut in the text. The machine reaches through, grabs the current contents of the box, and drops it into the sentence. This is <strong>interpolation</strong>, and you will use it constantly.</div></div>
</div>

## Why this matters more than it looks

Naming is the first act of all abstraction — and abstraction is the whole craft of AI. Later, a single name like `w` will hold not a 9 but a grid of *ten million* numbers: the tunable dials of a neural network. The mechanism is identical. A box with a name on it. The only thing that changes is the size of what fits inside.

There is a deeper habit hidden in this lesson: **names mean things**. You could have called the boxes `x`, `y`, `z`. You did not — and a month from now, `total` will still tell you what it holds while `x` would have forgotten. In Galva this philosophy goes further than in any other language: even the *dimensions of your data* have names, not numbers. That is Part 1, and it is the reason neural networks in Galva can be checked for shape errors before they ever run.

## Try it yourself

Store your birth year in a box, subtract it from the current year, and interpolate the answer into a sentence. Then change only the birth year — notice how the sentence corrects itself. You have just written your first *reusable* program: the logic stays, only the data changes. That separation — logic here, data there — is the seed of every training loop in AI.

**Next: [the tireless loop](/academy/spark/tireless-loop/) — making the machine repeat without mercy.**
