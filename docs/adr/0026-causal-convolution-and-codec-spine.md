# ADR 0026 — Causal convolution, dilation, upsampling: the codec spine

## Status

Accepted — implemented in the interpreter with native parity.

## Context

The audio-codec research study (`docs/research/audio-codecs.md`) surveyed the
field before any design: every neural codec encoder/decoder since SoundStream
is a stack of **causal** conv1d (padding toward the past only, so the model
can stream), with **dilated** residual blocks (dilations 1, 3, 9 widen the
receptive field at no cost) and decoder upsampling. Galva's conv1d (ADR 0010)
had stride and asymmetric padding internally, but no causal padding surface,
no dilation, no upsampling — the three primitives the codec spine needs.

## The governing constraint (Moussa, January 2027)

**Galva ships a language, never data or weights.** A user must be able to:

1. use the reference codec — which will be *pure Galva code in `std/`*, an
   architecture one can read, never a binary blob;
2. train their own codec model on their own data;
3. write their own codec from scratch in Galva and train it — including
   architectures nobody has invented yet.

Every codec primitive must therefore be *general machinery*, never the shape
of one particular codec. This ADR adds no codec — it adds the convolutions
any codec (or any other temporal architecture) is made of.

## Decision

Three extensions to the sliding semantics of §6:

**Causal padding** — `padding: causal` pads each sliding axis with
`(window − 1) × dilation` zeros before and zero after: the output at time `t`
never depends on input after `t`. Output length equals input length
(stride 1); with stride it is exactly `ceil(input / stride)`, like `same` —
the difference is *where* the padding goes, and that difference is the
streaming property.

**Dilation** — `dilation: n` spreads the kernel window positions `n` input
positions apart: effective window span `(window − 1) × dilation + 1`, same
number of taps. Default 1. Per-axis dilation remains future work, honestly
named.

**Upsampling** — `upsample(x, factor: n, over: time)` repeats every position
of the named axis `n` times (nearest-neighbour). The modern decoder pairing —
upsample then a smooth convolution — is also the anti-aliasing-friendly one.
Transposed convolution is the alternative decoder primitive; it is future
work, stated honestly rather than half-implemented.

Autodiff: dilation and causal padding are data-movement, their gradients are
the same scatter operations as strided conv already uses. Upsampling's
gradient sums the repeated positions — the exact transpose of replication.

## Consequences

- The encoder and decoder skeletons of every codec in the literature become
  expressible in pure Galva: causal strided conv down, dilated residual
  blocks, upsample+conv up.
- Streaming execution (carrying conv state across calls) is a separate
  language-semantics decision and gets its own ADR if and when it lands —
  causal padding is the mathematical prerequisite, not streaming itself.
- Nothing here is audio-specific: causal convolution is the correct primitive
  for any temporal architecture, including ones not invented yet.
