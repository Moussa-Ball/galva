# ADR 0013 — The trainable tokenizer: a model you train, like any other

## Status

Proposed — completes the M4 scope word "tokenizers".

## Context

M4's scope line promises tokenizers. Today exactly one exists: `charTokens`,
the fixed character-level mapping tiny-gpt trains on. The aspirational
pipeline of `examples-planned/hello-gpt.gva` writes `tokenize("bpe")` — a fixed vocabulary handed
to you from outside, which is precisely the wrong shape for Galva: a
tokenizer is a *model trained on a corpus*, and in a language whose promise
is progressive power, the user trains it like anything else.

The granularity trade-off is real and documented: character-level is exact
but long (attention costs quadratically in sequence length, and the model
spends depth re-assembling characters into words); large fixed vocabularies
are short but frozen. The honest answer is not to pick one — it is to let
the user train the tokenizer their model needs on the corpus they have.

Byte-pair encoding is the right algorithm to start with, and not by fashion:
its training loop is *counting pairs and merging the most frequent* — a few
dozen lines of honest arithmetic with no hidden magic, exactly what a user
of this language should be able to read. Unigram and wordpiece are later
members of the same family; the design below leaves them room without
promising them.

## Decision

### 1. A tokenizer is a value trained on a corpus

```galva
tok    = trainTokenizer("corpus/*.txt", vocab: 2000)
ids    = tok.encode("to be or not to be")   // [tokens] — the dynamic axis of data
stream = tok.encodeFile("corpus/*.txt")     // the corpus as one stream — encode once
back   = tok.decode(ids)                     // text again
```

`trainTokenizer` reads the corpus, starts from the character vocabulary, and
repeatedly merges the most frequent adjacent pair until the vocabulary
reaches `vocab` — fully deterministic, and there is no seed because there is
no randomness: the same corpus gives the same merges every time. The result is a first-class value: an object carrying the merge
table and the vocabulary, with `encode`/`decode` methods. It is data, not a
global — two tokenizers trained on two corpora coexist, and a model carries
its tokenizer the way it carries its weights.

### 2. Encoding is greedy longest-match, decoding is exact

`encode` walks the text applying the merge table in training order — the
same deterministic rule every BPE implementation shares — and yields a
`[tokens]` tensor of ids, the dynamic axis of ADR 0011. `encodeFile` encodes
a whole corpus file (or glob) as one stream, because the training pipeline
encodes once and then batches. `decode` inverts it exactly: concatenating
the pieces reproduces the input byte for byte. An
unseen character at encode time is a runtime error naming the character —
never a silent substitution, because silent token corruption is how training
data quietly rots.

### 3. Character-level stays, as the floor of the family

`charTokens` does not move — it is the vocabulary floor every trained
tokenizer starts from, and the right answer when sequences are short. The
family is honest: `charTokens` for characters, `trainTokenizer` for learned
subwords, and the docs state the trade-off instead of hiding it.

## Consequences

- The M4 scope word "tokenizers" is satisfied honestly: the character floor
  plus a trainable subword tokenizer the user owns.
- `examples-planned/hello-gpt.gva`'s pipeline (`tokenize("bpe")` on the fly) stays aspirational
  for one honest reason: it writes the fixed-vocabulary style this ADR
  deliberately does not implement. The example is updated to the trainable
  form in the same change — the front page must show what the language
  actually believes.
- Training a tokenizer is one-shot preprocessing in the interpreter; it does
  not need M5's compiler to be useful, because encoding a corpus once costs
  far less than training a model on it.
