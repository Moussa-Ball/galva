# ADR 0010 — Convolutions over named axes

## Status

Accepted.

## Context

M4's remaining pieces include convolutions — the missing primitive between the
transformer library and every vision, audio and signal workload (M10 builds on
them). The checker already knows the names `conv1d`, `conv2d`, `maxPool2d`,
`avgPool2d` as builtins typed "unknown shape", but nothing is specified,
implemented or verified. Rule 4 applies: spec first, semantics in an ADR.

The design question is real. A convolution is not a plain contraction: the
kernel window is *smaller* than the spatial axis it travels along, and it is
applied at every position. In a positional system this is unambiguous because
axes are numbered. In Galva the name is the axis — so the pairing between a
kernel window axis and the spatial axis it slides over must be expressed
without positions, and the rule "two axes with the same name must have the
same size" (SPEC §6.1) meets its first principled exception: a sliding window
axis shares the spatial axis's name precisely *because* it travels along it,
while having a different (smaller) size.

## Decision

**Convolution is a sliding contraction, expressed entirely by name.**

```galva
y = conv2d(x, w, over: chan, padding: same)
```

- `x` is the input — e.g. `[batch, chan, height, width]` for `conv2d`,
  `[batch, chan, width]` for `conv1d`. Any leading axes (`batch`, or several)
  pass through as batch dimensions, exactly as in `dot`.
- `w` is the kernel — e.g. `[out, chan, kh, kw]`… except the window axes are
  **named after the spatial axes they slide over**: `[out, chan, height, width]`
  with `height`/`width` small (the window sizes). The output-channel axis is
  whatever the kernel's extra axis is named — `out` here, never prescribed.
- `over:` names the contracted axis — the input channels, reduced completely
  like in `dot`. It is required and must exist in both operands with equal
  size. Everything else shared between `x` and `w` **slides**.
- A sliding pair shares its name *by design*: the window axis `height` in `w`
  travels along the spatial axis `height` in `x`. The output keeps the axis
  name with a new size — same direction, fewer positions. This is the single,
  documented exception to the same-name-same-size rule: it is not two axes
  that happen to disagree, it is one direction seen at two scales, and the
  operation *is* the travel from one to the other.
- Output size along a sliding axis: `floor((input + 2·padding − window) / stride) + 1`.
  `stride` is an integer (default 1) applied to every sliding axis.
  `padding` is an integer count of zero-valued positions added on both sides of
  every sliding axis, or the word `same` — output size equals input size
  (valid for stride 1 and odd window sizes; anything else is an error in plain
  words). No dilation, no per-axis stride in the first version — the spec says
  so, and the error messages say so too, rather than silently ignoring them.
- Any kernel axis that is neither `over` nor a sliding pair with the input is
  an error in plain words — no guessing what a window slides over. A spatial
  input axis the kernel does not mention is passed through as a batch axis —
  consistent with the rest of the algebra, and it is what grouped and
  depthwise convolutions will build on.
- `maxPool2d` / `avgPool2d` are the same sliding motion without a kernel and
  without contraction: `maxPool2d(x, window: 2)` halves each spatial axis
  (stride defaults to the window). They reduce positions, never channels.

**Gradients** are the classical ones, derived on the named-axis IR: the input
gradient is the correlation of the output gradient with the kernel, the kernel
gradient the correlation of the input with the output gradient — both exact,
both verified against finite differences like every differentiable op
(AGENTS.md §6). No gradient flows through pooling indices, mirroring the
comparison rule: the argmax inside max-pooling is a choice.

## Consequences

- SPEC §6 gains a convolution subsection stating exactly this; the examples in
  it are real and checked by the suite.
- The checker's `conv1d`/`conv2d` typing stops being "unknown shape": sliding
  output sizes are computable statically whenever input, window, stride and
  padding are known — one more thing caught before running.
- Vision examples (`learn-mnist` with convolutions, then M10) become writable.
- Deferred, honestly: dilation, per-axis stride/padding, groups, transposed
  convolutions, `padding: same` for even windows. Each is an additive slice
  with its own tests when a real workload needs it.
