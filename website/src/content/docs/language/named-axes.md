---
title: Tensors with named axes
description: Named axes are the heart of Galva — operations are checked by name, not by position.
---

Named axes are the heart of Galva. An axis carries the name of the variable that decides its size, and operations are checked by name rather than position.

## Why positions fail

In most AI code, a tensor is a list of anonymous dimensions. Is it `[batch, tokens, dim]` or `[tokens, batch, dim]`? The compiler cannot tell, so it cannot help — you find out at runtime, deep inside a training run.

## How names fix it

<!-- galva: fragment -->
```galva
q, k, v = qkv(norm(x)).split(
  q: [kvHeads, heads / kvHeads, headDim],
  k: [kvHeads, headDim],
  v: [kvHeads, headDim],
)
```

Every intermediate tensor knows what its axes mean. Operations say which axes they work over:

<!-- galva: fragment -->
```galva
scores  = dot(q, k, over: headDim) / sqrt(headDim)
weights = softmax(scores, over: keys)
out     = dot(weights, v, over: keys)
```

Read it once and you know exactly what happens: the contraction runs over `headDim`, the softmax over `keys`. Nothing is positional, nothing is implicit.

## Renaming when meaning changes

When two tensors share an axis position but not a meaning — queries attend *over keys*, they are not the same axis — you say so explicitly:

<!-- galva: fragment -->
```galva
k = k.rename(tokens, keys)
v = v.rename(tokens, keys)
```

The cost is one honest line per tensor; the payoff is that every later mismatch is caught before the program runs.

## Convolutions slide by name

**Available** — a convolution is the same idea in motion: the kernel window axes share the names of the input spatial axes they travel along, `over:` names the contracted channel axis, and the one kernel axis the input does not have is the output channels:

<!-- galva: fragment -->
```galva
chan = 3
width = 32
out = 16
image = randn([chan, width])
filt  = weights([out, chan, width: 5])
y = conv1d(image, filt, over: chan)
```

The kernel's `width` axis is 5 wide while the input's is 32 — same name, different sizes, so the window *slides* along `width`. The output keeps the input's spatial axis names with their computed sizes, so everything downstream composes without relearning the shape. `stride:` steps the window, and `padding: same` pads (asymmetrically when needed) so the output length is `ceil(n / stride)`:

<!-- galva: fragment -->
```galva
y = conv2d(image, filt, over: chan, stride: 2, padding: same)
```

Both `conv1d` and `conv2d` differentiate — `loss.backward()` flows through them, as `examples/learn-conv.gva` shows end to end. They compile natively byte-exact with the interpreter, gradients included — a gradient-descent loop learning a conv kernel produces byte-identical output in both engines.

**Causal convolution and upsampling** — the spine of temporal architectures (ADR 0026): `padding: causal` pushes the window's whole span to the past, so the output at `t` never reads input after `t` — the streaming property; `dilation: n` spreads the taps `n` positions apart, widening the receptive field at no cost; and `upsample(x, factor: n, over: time)` repeats positions nearest-neighbour, the decoder half paired with a smoothing convolution. All differentiate, all byte-exact native — dilated causal convs and upsampling verified against finite differences.

<!-- galva: fragment -->
```galva
enc = conv1d(x, w, over: chan, stride: 2, padding: causal, dilation: 3)
dec = conv1d(upsample(enc, factor: 2, over: time), w2, over: chan, padding: causal)
```

## Joining tensors with `concat`

**Available** — `concat(x, y, over: tokens)` joins two tensors along a named axis. The inputs must carry the same axes in the same order; the concatenated axis may differ in size, and the output axis size is the sum. The gradient slices back along the same axis, so joins inside a model train:

```galva
first  = tensor([1, 2, 3], axes: [tokens: 3])
second = tensor([4, 5], axes: [tokens: 2])
joined = concat(first, second, over: tokens)   // [tokens: 5] — 1, 2, 3, 4, 5
```

`concat` runs in the interpreter and compiles natively, byte-exact in both.

## Rotary position embedding with `rope`

**Available** — `galva.nn` provides `rope(x, tokens, headDim, theta = 10000)`, the rotary position embedding of modern transformers, written in plain Galva — you can read every line in `std/nn.gva`. It rotates the pairs of the feature axis by position-dependent angles, so attention scores depend on the *distance* between tokens rather than their absolute positions:

```galva
use galva.nn
tokens = 128
headDim = 64
q = randn([tokens, headDim], seed: 0)
qRot = rope(q, tokens, headDim)
```

Position 0 is the identity rotation; position `p` rotates pair `i` by the angle `p · theta^(−2i/headDim)`. The implementation is ordinary arithmetic — `iota`, broadcasting, `sin`/`cos`, `narrow`, `concat` — because progressive power is the rule: no hidden magic. It runs in the interpreter and compiles natively, byte-exact in both.
