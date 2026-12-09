---
title: "Embeddings: the map of meanings"
description: Words as coordinates — how a table of learned numbers gives every word a home in a landscape where distance is meaning.
part: 3
order: 3
---


## The problem

A photo arrives as numbers naturally — pixels already are numbers. But a word? "Cat" is not a number. You could number the words in the dictionary — cat is #4532 — but what would the numbers *mean*? Is cat #4532 "close to" dog #4533? The numbering is arbitrary; the arithmetic would be noise.

Yet here is a fact to sit with: machines can only multiply and add. For a machine to reason about words, **words must become coordinates** — positions in a space where the arithmetic is meaningful. Where, ideally, words close in meaning sit close in space.

The solution is one of the great ideas of modern AI, and it is audacious: *do not design the coordinates — learn them.*

## The idea: meaning from neighbors

The linguist John Firth wrote in 1957: *"You shall know a word by the company it keeps."* Cat and dog appear in similar sentences — "the ___ sat on the mat", "feed the ___", "my ___ is sleeping". If two words keep the same company, they mean similar things. Meaning is usage.

So give every word a small grid of numbers — a few dozen coordinates — initialized randomly. Then train: words used in similar ways should end up with similar coordinates. The training is the five organs you know, nothing else. And when it converges, something astonishing has happened: **the machine has invented geography for meaning**. Cat and dog are neighbors. Paris and France sit in the same relation as Rome and Italy — so much so that subtracting coordinates and adding others performs *analogies*. Nobody put that structure in. It crystallized out of usage, the way frost crystallizes on a window.

That grid of coordinates is an **embedding**. Each word's coordinates are read off a table — one row per word — by the simplest operation imaginable:

## In Galva: a lookup, honestly

```galva
vocab = 6
dim = 4
toks = 3

// the learned table: one row of coordinates per word in the vocabulary
tokEmbed = randn([vocab, dim], seed: 1) * 0.02

// a sentence is a list of word-numbers — the great translation at work
ids = tensor([0, 2, 4], axes: [toks])

// "embed the sentence" = fetch each word's row. That is all it ever was.
x = gather(tokEmbed, ids, over: vocab)
print(x.shape)
```

```
toks 3 × dim 4
```

<div class="dissect">
<div class="dissect-row"><div class="dissect-code">tokEmbed = randn([vocab, dim], seed: 1) * 0.02</div><div class="dissect-note">The table — one row of 4 coordinates per word. Industry tables have hundreds to thousands of coordinates per word and vocabularies in the tens of thousands. The shape is identical.</div></div>
<div class="dissect-row"><div class="dissect-code">gather(tokEmbed, ids, over: vocab)</div><div class="dissect-note">For each word-number in the sentence, fetch its row from the table. The result: the sentence is now a grid of numbers — three words, four coordinates each — ready for arithmetic. This exact line appears in the real GPT you will dissect two lessons from now.</div></div>
</div>

Here is the part worth pausing on: the table starts as *noise* — `randn`, random coordinates, meaningless geography. Then training begins, and the backward walk reaches all the way into this table, nudging each word's coordinates, because the table is just more dials. Six weeks of training later, the geography of an entire language has been sculpted by nothing but hotter-and-colder. Embeddings are not a trick added to deep learning. They are the proof that *meaning itself* is learnable by gradient descent.

## Carry forward

Whenever a model "understands" text, the first thing that happened inside was this: word-numbers became coordinates in a learned geography. Vision transformers do it for image patches, recommender systems for products, protein models for amino acids. Anything categorical can be given a home in a space where distance means similarity — and the home is always learned, never designed.

**Next: [attention](/academy/zoo/attention/) — the mechanism that let machines read with understanding, and the heart of the transformer.**

## The papers behind this lesson

- **Mikolov, Chen, Corrado & Dean, "Efficient estimation of word representations in vector space" ([arXiv:1301.3781](https://arxiv.org/abs/1301.3781), 2013)** — word2vec: the discovery that meaning becomes geometry — that `king - man + woman` lands on `queen`.
- **Read:** [Jay Alammar, "The illustrated word2vec"](https://jalammar.github.io/illustrated-word2vec/) — the clearest visual tour of how words become coordinates.
