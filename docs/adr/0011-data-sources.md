# ADR 0011 — Data sources: text, images, and the batches they yield

## Status

Proposed — decides SPEC open questions #1 (dynamic-axis naming) and #3 (I/O errors)
as far as data loading is concerned.

## Context

M4's scope promises data sources for text and images, and the aspirational examples
(`examples-planned/vision.gva`, `learn-mnist.gva`, `examples-planned/train-loop.gva`) already write them:

```galva
data = images("mnist/train/")
texts = text("corpus/*.txt")
```

Nothing exists today: no file reading in the language, no batching, no answer to
two of the SPEC's four open questions. Rule 4 applies: the design lands here first.

The questions interact. A data source produces tensors whose sizes are only known
at runtime — the number of files, the length of a corpus — so it is the first
place *dynamic axes* appear (SPEC §6.1 already reserves the mechanism: "dynamic
axes get their names from data sources"). And reading files is the first
user-facing I/O, so it forces the error-handling question out of its corner.

## Decision

### 1. Dynamic axes carry the source's names

`text(path)` reads a corpus and yields `[tokens]` — one axis, the stream — or
`[batch, tokens]` once batched. `images(path)` yields `[batch, height, width,
channels]` — exactly the names SPEC §6.1 already promises. These names are part
of the language, documented in the spec, because they are the contract every
downstream operation aligns on.  `height`/`width` are the axes convolutions slide
over (ADR 0010) and `channels` the one they contract — models write
`over: channels`. One name, one story, everywhere.

Sizes are runtime values. The checker treats them as dynamic axes: named, sized
unknown, compatible by name — the machinery ADR 0009 and §6.1 already describe.
Nothing new in the type system; the sources are simply the first place the
machinery meets real data.

### 2. Batching is explicit and simple

A source yields examples; `x.batched(n)` groups them along a leading `batch`
axis. The last partial batch is dropped in training order — silently keeping a
short batch would change every shape-dependent downstream size; silently
*dropping* data in evaluation would be worse, so evaluation code slices
explicitly. Shuffling is `x.shuffled(seed: …)` — deterministic by default, the
same seed giving the same order (AGENTS.md §5).

### 3. I/O failure is a runtime error in plain words — never a silent empty

A missing file, an unreadable image, a glob that matches nothing: each is a
runtime error that names the path and the reason, in the diagnostic format of
SPEC §16. Not `none` — an empty corpus is not the same shape of nothing as an
absent optional value, and forcing every training script to unwrap file reads
would punish the common case for the rare one. Not exceptions — the language
has no exception machinery and this ADR does not add one. The justification for
a runtime rather than compile-time failure, required by AGENTS.md §9: the
filesystem is not knowable at compile time, full stop. What *is* checkable at
compile time — the types and axis names of what a source yields — is checked.

## Consequences

- SPEC gains a data-sources section stating exactly this; open questions #1 and
  #3 are marked decided-as-far-as-data-loading (question #3 stays open for
  non-I/O error design).
- `examples-planned/vision.gva` and `learn-mnist.gva` become writable for real; the tokenizer
  piece (`charTokens` exists today for tiny GPT) generalizes in a later slice.
- Deferred honestly: image formats beyond the simplest decodable ones, sharded
  or streamed corpora larger than memory, asynchronous prefetching.
