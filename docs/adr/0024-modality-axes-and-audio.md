# ADR 0024 — Modality axes and the audio data source

## Status

Accepted, 2026-12-29.

## Context

M10 opens the modalities chapter. The axis system already carries the seed of
the design: `images()` yields `[batch, height, width, channels]` and `text()`
yields `[tokens]` — the axis *names* are the contract every downstream
operation aligns on. Convolution already enforces it implicitly: a kernel axis
that is neither `over` nor a sliding pair is a compile error.

What the language lacks is the second modality the roadmap promises: audio —
a data source and the operation that turns pressure-over-time into something
a network can learn from.

## Decision

- **Semantic axis names, not a new type system.** `time`, `freq`, `frames`,
  `height`, `width`, `channels`, `batch`, `tokens` stay ordinary axis names —
  the contract is already by name, and operations that require specific axes
  (conv2d's sliding pair, `spectrogram`'s `time`) reject anything else with
  the diagnostics the language already has. No parallel mechanism.
- **`audio(path)`** reads a WAV file (PCM 16-bit or IEEE-float, mono or
  stereo) and yields `[time, channels]` — `channels` sized 1 for mono so the
  contract is uniform. A directory or glob yields `[batch, time, channels]`;
  heterogeneous lengths are a runtime error in plain words, never silent
  truncation. Other encodings are errors naming what the file actually is.
- **`spectrogram(x, window:, hop:)`** is a sliding window over the `time`
  axis — the same semantic as a convolution slide — producing `freq` with
  `window/2` bins of magnitude. Deterministic radix-2 FFT, implemented once
  in `galva-tensor` so interpreter and compiled binaries are identical by
  construction. `window` must be a power of two; a non-power is an error, not
  a silent zero-pad.
- Mel-frequency warping, video, and the modality ops beyond `audio`/
  `spectrogram` land in their own slices — the axis contract is laid out so
  they extend it rather than revise it.

## Consequences

- Cross-modality nonsense fails statically with the same machinery as
  everything else: `audio` fed to a `height`/`width` kernel is a compile
  error because the names do not exist — no special-casing needed.
- The interpreter remains the oracle; the FFT lives in the shared tensor
  crate so native parity is free.
