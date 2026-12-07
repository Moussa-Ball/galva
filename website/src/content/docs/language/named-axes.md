---
title: Tensors with named axes
description: Named axes are the heart of Galva — operations are checked by name, not by position.
---

Named axes are the heart of Galva. An axis carries the name of the variable that decides its size, and operations are checked by name rather than position.

## Why positions fail

In most AI code, a tensor is a list of anonymous dimensions. Is it `[batch, tokens, dim]` or `[tokens, batch, dim]`? The compiler cannot tell, so it cannot help — you find out at runtime, deep inside a training run.

## How names fix it

```galva
q, k, v = qkv(norm(x)).split(
  q: [kvHeads, heads / kvHeads, headDim],
  k: [kvHeads, headDim],
  v: [kvHeads, headDim],
)
```

Every intermediate tensor knows what its axes mean. Operations say which axes they work over:

```galva
scores  = dot(q, k, over: headDim) / sqrt(headDim)
weights = softmax(scores, over: keys)
out     = dot(weights, v, over: keys)
```

Read it once and you know exactly what happens: the contraction runs over `headDim`, the softmax over `keys`. Nothing is positional, nothing is implicit.

## Renaming when meaning changes

When two tensors share an axis position but not a meaning — queries attend *over keys*, they are not the same axis — you say so explicitly:

```galva
k, v = k.rename(tokens, keys), v.rename(tokens, keys)
```

The cost is one honest line; the payoff is that every later mismatch is caught before the program runs.
