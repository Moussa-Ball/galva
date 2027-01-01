---
title: Data sources
description: text() and images() read real files into named-axis tensors — batching and shuffling included.
---

**Available** — a data source reads files and yields tensors whose axis names are part of the language, so everything downstream aligns by name like any other tensor.

## Text

<!-- galva: fragment -->
```galva
corpus = text("shakespeare.txt")   // one stream on the tokens axis
print(corpus.shape)                // tokens 1115394
```

`text(path)` reads a file — or every file matching a glob like `"corpus/*.txt"`, in sorted order so every run reads the same stream — as character ids on a deterministic vocabulary. The same vocabulary backs `detokenize`, so ids decode back exactly.

## Images

<!-- galva: fragment -->
```galva
imgs = images("mnist/train/")      // [batch, height, width, channels]
```

`images(path)` reads a directory (or glob) of images, sorted, and stacks them along a leading `batch` axis. Values are normalized to the 0–1 range. The first version decodes PGM and PPM natively — PNG and JPEG land with the codec slice, and asking for one today says so in plain words rather than failing mysteriously. All images in one batch must share a shape.

## Audio: samples in, spectra out

`audio(path)` reads a WAV file — PCM 8/16/24/32-bit or IEEE-float, mono or stereo — and yields `[time, channels]`, with `channels` sized 1 for mono so the contract is uniform. A directory or glob yields `[batch, time, channels]`; clips of different lengths are a runtime error in plain words, never a silent truncation. Compressed files are errors naming the format they actually carry.

<!-- galva: fragment -->
```galva
snd   = audio("drum.wav")               // [time, channels]
clips = audio("dataset/*.wav")          // [batch, time, channels]
spec  = spectrogram(snd, window: 256, hop: 128)
// spec has axes [time, channels, freq] — time slides, freq appears
```

`spectrogram(x, window: N, hop: H)` slides a Hann-tapered window along `time` — the same sliding semantics as a convolution — and yields the magnitudes of `N/2` frequency bins on a new `freq` axis. `window` must be a power of two (the radix-2 FFT needs it); `hop` defaults to `window/2`. Phase is dropped, explicitly. The same FFT runs in the interpreter and in compiled binaries — one algorithm in the shared engine, byte-exact by construction.

**Mel spectrograms — differentiable end to end** (ADR 0027): `melSpectrogram(x, window: N, hop: H, bands: B, rate: R)` computes the *power* spectrum and contracts it into `B` triangular mel filters on a new `mel` axis — the librosa/Slaney standard, `mel(f) = 2595·log10(1 + f/700)`. `rate:` is required in Hz because mel is a physical scale. Unlike `spectrogram`, the gradient flows all the way back into the waveform — so the reconstruction loss of the audio literature trains directly:

<!-- galva: fragment -->
```galva
loss = mean(abs(melSpectrogram(yhat, window: 256, bands: 40, rate: 8000)
              - melSpectrogram(y, window: 256, bands: 40, rate: 8000)), over: mel)
```

Verified against finite differences in gradcheck, byte-exact natively, and physically: a 440 Hz sine at 8 kHz lands its energy in the mel band spanning 369–620 Hz.

Cross-modality nonsense needs no special rule: `audio` output fed to a `height`/`width` kernel is the same compile error as any missing axis — the names are the contract.

## Batching and shuffling

<!-- galva: fragment -->
```galva
batches = examples.batched(32)     // groups 32 consecutive examples
shuffled = examples.shuffled(seed: 7)
```

`x.batched(n)` groups `n` consecutive examples of the leading axis into a new leading `batch` axis; the last partial batch is dropped, because keeping it would change every downstream shape silently. `x.shuffled(seed:)` permutes the leading axis deterministically — same seed, same order, every run. `images`, `batched` and `shuffled` compile natively too, with the same results as the interpreter.

## Errors in plain words

A missing file, an unreadable image, a glob that matches nothing — each is an error that names the path and the reason. Never `none`, never an empty tensor pretending to be data: an absent corpus is not the same kind of nothing as an absent optional value.

## Tokenizers you train yourself

**Available** — a tokenizer is not a fixed table handed down from outside: it is a small model trained on your corpus, and Galva treats it exactly that way (ADR 0013, SPEC §6.6):

<!-- galva: fragment -->
```galva
tok    = trainTokenizer("corpus/*.txt", vocab: 2000)
ids    = tok.encode("to be or not to be")   // [tokens] — piece ids
stream = tok.encodeFile("corpus/*.txt")     // the whole corpus as one stream
text   = tok.decode(ids)                     // byte-for-byte back
```

`trainTokenizer` starts from the character vocabulary and repeatedly merges the most frequent adjacent pair — byte-pair encoding, honest arithmetic you can read: counting pairs and merging. Fully deterministic, no seed, because there is no randomness. The tokenizer is a first-class value: train one per corpus, carry it with the model like its weights.

The trade-off is yours to make, and the docs say it rather than hiding it: character-level (`charTokens`) is exact but makes long sequences — attention costs quadratically in length; learned subwords compress the stream but freeze the vocabulary at training time. An unseen character at encode time is an error naming it — never a silent substitution, because silent token corruption is how training data quietly rots. Training and encoding compile natively byte-exact with the interpreter — and run in both engines, so the pipeline you prototype with `galva run` is the one `galva build` ships.
