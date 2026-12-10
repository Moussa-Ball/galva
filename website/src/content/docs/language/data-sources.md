---
title: Data sources
description: text() and images() read real files into named-axis tensors — batching and shuffling included.
---

**Available** — a data source reads files and yields tensors whose axis names are part of the language, so everything downstream aligns by name like any other tensor.

## Text

```galva
corpus = text("shakespeare.txt")   // one stream on the tokens axis
print(corpus.shape)                // tokens 1115394
```

`text(path)` reads a file — or every file matching a glob like `"corpus/*.txt"`, in sorted order so every run reads the same stream — as character ids on a deterministic vocabulary. The same vocabulary backs `detokenize`, so ids decode back exactly.

## Images

```galva
imgs = images("mnist/train/")      // [batch, height, width, channels]
```

`images(path)` reads a directory (or glob) of images, sorted, and stacks them along a leading `batch` axis. Values are normalized to the 0–1 range. The first version decodes PGM and PPM natively — PNG and JPEG land with the codec slice, and asking for one today says so in plain words rather than failing mysteriously. All images in one batch must share a shape.

## Batching and shuffling

```galva
batches = examples.batched(32)     // groups 32 consecutive examples
shuffled = examples.shuffled(seed: 7)
```

`x.batched(n)` groups `n` consecutive examples of the leading axis into a new leading `batch` axis; the last partial batch is dropped, because keeping it would change every downstream shape silently. `x.shuffled(seed:)` permutes the leading axis deterministically — same seed, same order, every run.

## Errors in plain words

A missing file, an unreadable image, a glob that matches nothing — each is an error that names the path and the reason. Never `none`, never an empty tensor pretending to be data: an absent corpus is not the same kind of nothing as an absent optional value.
