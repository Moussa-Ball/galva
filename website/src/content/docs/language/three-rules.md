---
title: The three rules
description: Galva adds exactly three ideas of its own — everything else is ordinary assignment, functions and objects.
---

Galva is deliberately small. It adds exactly three ideas of its own; everything else is assignment, functions and objects you already know.

## Rule 1 — dimensions have names

A dimension is named after the variable that gives its size. With `heads = 64`, the axis is called `heads` — everywhere, automatically.

<!-- galva: fragment -->
```galva
scores = dot(q, k, over: headDim) / sqrt(headDim)
```

You never write `-1`, count axis positions, or guess which of two `64`s is the right one. When shapes do not fit, the compiler can speak your language back to you: *"rope expects headDim = 64, but k has headDim = 80"*.

## Rule 2 — data flows forward

`->` pipes a value into the next function: `a -> f(b)` means `f(a, b)`.

<!-- galva: planned -->
```galva
return tokens -> embed -> blocks -> norm -> output
```

Code reads in the order data moves, like a diagram on a whiteboard — no deeply nested parentheses to unwind inside your head.

## Rule 3 — objects fill what they name

Passing an object to a layer fills every parameter that has the same name:

<!-- galva: fragment -->
```galva
config = { dim: 2880, heads: 64, kvHeads: 8, headDim: 64 }
attention = Attention(config, sliding: true)
```

`dim`, `heads`, `kvHeads` and `headDim` are filled from `config`; `sliding` is given explicitly. No forwarding boilerplate, no long parameter lists copied by hand.

## What Galva leaves out

No `this`, no `new`, no classes, no semicolons, no implicit conversions, exactly one way to write most things. Simplicity is a feature the compiler enforces — small grammar, small surprises.
