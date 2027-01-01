# ADR 0027 — `melSpectrogram`: the perceptual frequency axis, differentiable end to end

## Status

Accepted — implemented in the interpreter with native parity.

## Context

The codec study: every audio loss and every audio frontend in the literature
is written on mel spectrograms — triangular perceptual filterbanks over the
power spectrum. And the codec training loss is L1 on mel spectrograms of the
*generated* waveform — which means the whole chain waveform → mel must carry
gradients. Galva's `spectrogram` (ADR 0024) is a data-side op producing a
detached tensor: fine for features, useless as a loss. Mel without autodiff
would be a feature extractor, not the codec's loss surface.

## Decision

`melSpectrogram(x, window: N, hop: H, bands: B, rate: R)`:

- `x` carries a `time` axis, as `spectrogram`; same sliding-window semantics,
  same Hann taper, same power-of-two radix-2 FFT — the magnitude is replaced
  by the **power** spectrum `re² + im²`, differentiable everywhere (magnitude
  is not, at zero — power is the literature's choice for mel anyway).
- The `bands` triangular filters are the librosa/Slaney standard, written in
  the spec exactly: `mel(f) = 2595·log10(1 + f/700)`, `bands + 2` points
  equally spaced in mel between 0 and `rate/2`, triangles normalized by
  `2 / (f_{b+1} − f_{b−1})` in Hz. No hidden variant — the formula is the
  contract.
- `rate:` is required, in Hz, because mel is a physical scale — a mel axis
  without a sample rate is meaningless. The output keeps `time` sliding and
  gains a `mel` axis of size `bands`.
- **The op is differentiable end to end**: the backward scatters through the
  transpose of the filterbank, the power derivative `2·re`, `2·im`, and the
  real-arithmetic inverse of the FFT — verified against finite differences in
  gradcheck like every differentiable op.
- Frame positions beyond the output bins carry no gradient — mathematically
  correct, not an approximation: the dropped bins are not part of the output.

## Consequences

- `loss = mean(abs(melSpectrogram(yhat) − melSpectrogram(y)))` trains in
  Galva — the reconstruction loss of the entire codec literature.
- The filterbank itself stays machinery inside the op; users who want a
  *different* perceptual scale write their own filterbank as a tensor and
  contract over `freq` — userland, per the governing constraint.
- `spectrogram` remains the magnitude data-side op, unchanged; the two are
  documented side by side with their difference named.
