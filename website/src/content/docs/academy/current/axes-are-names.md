---
title: Axes are names
description: Why Galva names the dimensions of every tensor — and how that one decision eliminates a whole species of AI bugs.
---

> **Part 1 — lesson 2.** The world becomes grids. Now the question that decides everything: how do you *talk about* a grid's directions?

Open any neural network written in a mainstream framework and you will meet code like this:

```
x.mean(dim=1)
y = torch.matmul(a, b.transpose(-2, -1))
```

`dim=1`? `-2`? These are the directions of the grid — referred to *by number*. Count from the left, count from the end, and heaven help you if the grid has five directions. Every practitioner of AI has lost hours to a bug that turned out to be the wrong axis — the operation was valid arithmetic applied to the wrong *meaning*. The machine cannot help: to it, all directions are just numbers.

Galva made a different decision. In Galva, directions are **names**:

```galva
rows = 2
cols = 3
grid = tensor([[1, 2, 3], [4, 5, 6]], axes: [rows, cols])

print(mean(grid, over: rows))
print(mean(grid, over: cols))

print(grid.shape)
```

```
tensor(cols 3) [2.500, 3.500, 4.500]
tensor(rows 2) [2.000, 5.000]
rows 2 × cols 3
```

## Dissecting it

<div class="dissect">
<div class="dissect-row"><div class="dissect-code">mean(grid, over: rows)</div><div class="dissect-note">"Collapse the <code>rows</code> direction — average along it." The rows axis is consumed; what survives is one value per column: (1+4)/2, (2+5)/2, (3+6)/2. The surviving tensor remembers: its only remaining direction is <code>cols</code>.</div></div>
<div class="dissect-row"><div class="dissect-code">mean(grid, over: cols)</div><div class="dissect-note">Same gesture along the other direction — one value per row survives: (1+2+3)/3, (4+5+6)/3. Two operations, same grid, completely different meanings — and the names make the difference <em>visible</em>, which is the whole point.</div></div>
<div class="dissect-row"><div class="dissect-code">grid.shape</div><div class="dissect-note">Ask a tensor what it is: it answers <code>rows 2 × cols 3</code>. Not "2×3" — the sizes <em>and their meanings</em>. A tensor in Galva never forgets what its directions are for.</div></div>
</div>

## Why this changes everything

Watch what the names let the machine do. Suppose your neural network expects a batch of photos — axes `batch` and `pixels` — and you hand it something whose axes are `batch` and `features`. In a numbered framework: silence, wrong numbers, a model that learns nothing, and a week of debugging. In Galva:

```
error[E0104]: axis `pixels` is missing — this tensor has axes [batch, features]
```

The machine catches the mistake *before the program ever runs* — because the names give it something to check. This is not a convenience. It is the difference between a bug that costs you a week and a bug that costs you eight seconds.

And there is a second, quieter benefit, which you will feel in Part 3: **code you can read**. `dot(inputs, w, over: pixels)` tells you what is happening — inputs flowing through weights, summed over pixels. `matmul(x, w)` tells you nothing. The world's AI code is full of operations that are arithmetic-correct and meaning-invisible. Galva's bet is that meaning-visible code is how more people get to build these machines. You are the test of that bet.

## The habit to build now

Never think "dimension 1" again. When you make a grid, ask: *what does each direction mean?* — examples in a batch, positions in a sentence, channels of a color, nodes in a layer. The name is the meaning, and in AI the meaning is the whole game. The arithmetic never changes; only the meanings do.

**Next: [the dot](/academy/current/the-dot/) — the single operation all of AI is built from.**
