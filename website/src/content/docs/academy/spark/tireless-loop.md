---
title: The tireless loop
description: Repetition is what computers are for — the for loop, and how a hundred additions fit in three lines.
---

> **Part 0 — lesson 3.** Programs can remember. Now: how do they *repeat*?

Here is a challenge: add up every number from 1 to 100. By hand, that is a hundred additions — boring, slow, error-prone. (The young Gauss famously did it in seconds with a trick, but suppose you have no trick.)

A computer has no need for the trick. It has something better: **it never gets bored**.

```galva
for i in 0..5 {
  print("iteration {i}")
}

total = 0
for i in 1..=100 {
  total = total + i
}
print("1 + 2 + ... + 100 = {total}")

measurements = [4, 9, 16, 25]
for m in measurements {
  print("measured {m}")
}
```

```
iteration 0
iteration 1
iteration 2
iteration 3
iteration 4
1 + 2 + ... + 100 = 5050
measured 4
measured 9
measured 16
measured 25
```

## Dissecting it

<div class="dissect">
<div class="dissect-row"><div class="dissect-code">for i in 0..5 {</div><div class="dissect-note">Read it as English: <em>for each i in the range from 0 up to 5</em>. The range <code>0..5</code> stops <strong>before</strong> 5, so i takes the values 0, 1, 2, 3, 4 — five rounds. Everything between the braces is the body: the part that repeats.</div></div>
<div class="dissect-row"><div class="dissect-code">total = 0</div><div class="dissect-note">Before the loop, an empty accumulator — a box starting at zero. Every pass will add into it. This pattern, <em>prepare a box, then let the loop fill it</em>, is one of the oldest in programming.</div></div>
<div class="dissect-row"><div class="dissect-code">total = total + i</div><div class="dissect-note">Read the right side first: take what is currently in <code>total</code>, add <code>i</code>. Then store the result back in the same box. The box walks forward through the additions: 0 → 1 → 3 → 6 → 10 → … After a hundred rounds it holds 5050 — three lines instead of a hundred.</div></div>
<div class="dissect-row"><div class="dissect-code">measurements = [4, 9, 16, 25]</div><div class="dissect-note">Square brackets build a <strong>list</strong>: several values in one box, in order. A loop can walk the list directly, no counting needed — each round, <code>m</code> is the next element.</div></div>
</div>

## Why this is half of AI

Strip everything else away, and training a neural network is a loop. Not a metaphor — literally the same shape you just wrote:

```
for each step of training {
    measure how wrong the machine is
    adjust the machine a little
}
```

That is it. GPT, diffusion models, AlphaGo — under everything, a tireless loop, making a machine slightly less wrong, millions of times in a row. The machine does not get bored, does not lose focus, does not stop at 100. It stops when you tell it to. In Part 2 you will write this loop yourself, for real, and watch a machine learn. You already know the hard part.

## Try it yourself

Compute the product of all numbers from 1 to 10 (the factorial of 10) — one character changes from the sum. Then ask: what happens if the range is empty, `for i in 10..0`? Try it. The answer — *nothing happens, and that is correct* — will matter later, when a loop over an empty dataset will quietly do nothing and you will need to understand why.

**Next: [building machines](/academy/spark/building-machines/) — functions, or how to build a tool once and use it forever.**
