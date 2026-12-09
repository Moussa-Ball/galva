---
title: Everything becomes numbers
description: Photos, sentences, sounds — how the world is translated into grids of numbers, and what a tensor is.
---

> **Part 1 — lesson 1.** You can program. Now: how does a machine *see the world*?

A computer has never seen a cat. It has no eyes, no concept of fur, no childhood memory of one. Yet machines recognize cats in photos better than most humans. How?

The answer is a translation — and understanding this translation is the moment AI stops being magic.

## The great translation

Look at a digital photo closely enough and it dissolves into little squares: **pixels**. Each pixel is just a color, and every color on a screen is three numbers — how much red, how much green, how much blue. So a photo is not a cat. A photo is *a grid of numbers*, millions of them, arranged in rows and columns.

The same trick works everywhere:

- **A sentence** is a sequence of words, and each word can be numbered — word #4532 in the vocabulary. A sentence becomes a list of numbers.
- **A sound** is air pressure wobbling over time. Measure it 44,100 times a second: a sound becomes a very long list of numbers.
- **A move in a game**, **a click on a website**, **a patient's temperature curve** — numbers, numbers, numbers.

Everything becomes numbers. And once everything is numbers, one single kind of machine — built of nothing but arithmetic — can learn to process *all of it*. That is why one technology suddenly works for vision, language, sound and science at once. Not because the machine understands cats. Because the whole world can be poured into the same shape: **grids of numbers**.

## The tensor: a grid with a shape

In Galva, a grid of numbers is a **tensor**. Here is the smallest interesting one — a real program, as always:

```galva
rows = 2
cols = 3
grid = tensor([[1, 2, 3], [4, 5, 6]], axes: [rows, cols])
print(grid)

print(grid + 10)
print(grid * 2)
print(grid + grid)
```

```
tensor(rows 2 × cols 3) [1.000, 2.000, 3.000, 4.000]
tensor(rows 2 × cols 3) [11.000, 12.000, 13.000, 14.000]
tensor(rows 2 × cols 3) [2.000, 4.000, 6.000, 8.000]
tensor(rows 2 × cols 3) [2.000, 4.000, 6.000, 8.000]
```

<div class="dissect">
<div class="dissect-row"><div class="dissect-code">rows = 2</div><div class="dissect-note">The grid is 2 cells high. The size is stored in a named box — and the name will turn out to matter far more than the number, as the next lesson shows.</div></div>
<div class="dissect-row"><div class="dissect-code">tensor([[1, 2, 3], [4, 5, 6]], axes: [rows, cols])</div><div class="dissect-note">Build the grid: two rows of three numbers. <code>axes:</code> declares the <em>meaning of each direction</em> — one direction runs along the rows, the other along the columns. Hold that thought.</div></div>
<div class="dissect-row"><div class="dissect-code">print(grid + 10)</div><div class="dissect-note">One gesture, every cell. You do not loop over the grid — the operation applies to all of it at once. This is the deep convenience of tensors: you think in <em>whole grids</em>, not in cells, and the machine handles the repetition.</div></div>
<div class="dissect-row"><div class="dissect-code">print(grid + grid)</div><div class="dissect-note">Two grids of the same shape combine cell by cell: 1+1, 2+2, 3+3… The shapes must match — and in Galva, the machine checks that <em>before running</em>, by name. More on that soon.</div></div>
</div>

## Why "tensor" and not "grid"?

A list is a one-dimensional grid: one direction. A table is two-dimensional: rows and columns. A color photo is *three*-dimensional: height, width, and the three color channels. A batch of thirty-two photos is four-dimensional. Video is five.

"Tensor" is simply the name for the general thing — a grid with any number of directions. Do not let the word intimidate you: you have used tables all your life. A tensor is a table that refused to stop at two dimensions.

And the directions have a proper name too: **axes**. The rows direction is an axis. The color-channel direction is an axis. Which brings us to Galva's deepest design decision — the one the whole language is built around.

**Next: [axes are names](/academy/current/axes-are-names/) — the decision that makes neural networks readable.**
