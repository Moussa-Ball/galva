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
