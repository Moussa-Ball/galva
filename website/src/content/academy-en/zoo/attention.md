---
title: "Attention: the spotlight"
description: The mechanism at the heart of the transformer — words consulting each other, dissected line by line from Galva's real standard library.
part: 3
order: 5
---


## The problem: words mean nothing alone

Read this sentence:

*The animal didn't cross the street because it was too tired.*

What is "it"? You know instantly — the animal. Now:

*The animal didn't cross the street because it was too wide.*

Now "it" is the street. Same sentence, one word changed, and the reference flips. You resolved this effortlessly — but how? Somehow, when you read "it", your mind *glances back* at the earlier words and asks: which of you are relevant to me? Meaning is not inside words. **Meaning is in the relationships between words.**

For decades, machines read sentences left to right, one word at a time, memory fading as they went — by the time "it" arrived, the animal was a distant blur. Attention, invented in 2014–2017, replaced that with something more human: **let every word consult every other word, directly, with a learned sense of what matters.**

## The mechanism in three moves

Each word carries its coordinates — its embedding. Now:

1. **Query, key, value.** Each word is transformed three ways, producing three vectors: a *query* ("what am I looking for?"), a *key* ("what do I contain?"), and a *value* ("what do I have to say if asked?"). Three learned dot products — machines you already know.
2. **Resonance.** Every word's query is dot-producted with every other word's key. The dot product — the atom — measures resonance: how much this key matches that query. High resonance: these words matter to each other.
3. **Mixing.** Each word absorbs a blend of the others' *values*, weighted by resonance. "It" absorbs mostly the animal's value, little of the street's. Meaning flows along the lines of relevance.

Every word listens to every word, weighted by learned relevance. That is attention. And here is the miracle of this academy: **you can read the real thing right now**, because Galva's standard library is written in Galva. This is `causalAttention` from `std/nn.gva` — the actual function the tiny GPT trains with:

```galva
export fn causalAttention(x, wq, wk, wv, wo, heads, headDim, tokens) {
  h = rmsNorm(x)
  hIn = h.rename(dim, dimIn)
  q = hIn.dot(wq, over: [dimIn]).split(dim, into: [heads, headDim])
  k = hIn.dot(wk, over: [dimIn]).split(dim, into: [heads, headDim])
  v = hIn.dot(wv, over: [dimIn]).split(dim, into: [heads, headDim])
  k = k.rename(tokens, keys)
  v = v.rename(tokens, keys)
  scores = q.dot(k, over: [headDim]) / (headDim ** 0.5)
  scores = scores + causalMask(tokens)
  attn = softmax(scores, over: keys)
  out = attn.dot(v, over: [keys])
  return out.dot(wo, over: [heads, headDim])
}
```

<div class="dissect">
<div class="dissect-row"><div class="dissect-code">q = hIn.dot(wq, over: [dimIn])…</div><div class="dissect-note"><strong>Three transformations.</strong> The same input is dotted with three different weight grids — wq, wk, wv — producing queries, keys, values. Three learned dot products: you know this machine. The <code>split</code> divides each result among several <em>heads</em> — parallel small attentions, each free to notice a different kind of relationship (grammar here, position there, meaning elsewhere).</div></div>
<div class="dissect-row"><div class="dissect-code">scores = q.dot(k, over: [headDim]) / (headDim ** 0.5)</div><div class="dissect-note"><strong>Resonance.</strong> Every query dotted with every key — a grid of relevance scores, word against word. The division is a small piece of engineering hygiene: scores grow with dimension, and oversized scores make the next step brittle. Scaling keeps the numbers sane. Papers call this <em>scaled dot-product attention</em>; you are reading it.</div></div>
<div class="dissect-row"><div class="dissect-code">scores = scores + causalMask(tokens)</div><div class="dissect-note"><strong>The blindfold for generation.</strong> When the machine writes text word by word, a word must not consult the future — that would be cheating. The mask adds minus-infinity to future positions, which the next line crushes to zero attention. A word may only look backward, exactly like you reading.</div></div>
<div class="dissect-row"><div class="dissect-code">attn = softmax(scores, over: keys)</div><div class="dissect-note"><strong>Relevance becomes proportions.</strong> Softmax turns raw scores into weights that sum to one — each word's attention is now a budget: 70% for this word, 20% for that, 10% elsewhere. Learned, per word, per example.</div></div>
<div class="dissect-row"><div class="dissect-code">out = attn.dot(v, over: [keys])</div><div class="dissect-note"><strong>The mixing.</strong> Each word receives its attention-weighted blend of the others' values. "It" walks away carrying mostly the animal's meaning. Relationships have flowed into coordinates.</div></div>
</div>

Twelve lines. No framework, no magic — the actual mechanism that, scaled up and repeated, writes poetry and passes bar exams. People who use other frameworks sometimes work for years without ever seeing these lines; the machinery is sealed inside optimized libraries. You have now read them in the exact form a training run executes.

## Why attention ate the industry

Attention is expensive — every word consults every word — but it buys three things nothing else does: **long-distance relationships** (the first and last word can speak directly), **parallelism** (all the dot products happen at once, which GPUs love — the secret reason this mechanism won), and **learned routing** (the machine decides per example what matters, rather than being wired for one pattern). In 2017 the paper *Attention Is All You Need* bet that these three advantages were enough, and built a machine from attention and little else. That machine is next — and you are ready for it.

**Next: [the transformer, assembled](/academy/zoo/transformer/) — the machine that changed the industry, line by line, in a version small enough to hold in your head.**

## The papers behind this lesson

- **Bahdanau, Cho & Bengio, "Neural machine translation by jointly learning to align and translate" ([arXiv:1409.0473](https://arxiv.org/abs/1409.0473), 2014)** — the birth of attention: letting a translator look back at the source words instead of compressing everything into one vector.
- **Vaswani et al., "Attention is all you need" ([arXiv:1706.03762](https://arxiv.org/abs/1706.03762), 2017)** — the paper that removed everything else: no recurrence, no convolution, only attention. The most influential architecture paper of the decade.
- **Read:** [Jay Alammar, "The illustrated transformer"](https://jalammar.github.io/illustrated-transformer/) — the classic visual walkthrough, and [distill.pub, "Attention and augmented recurrent neural networks"](https://distill.pub/2016/augmented-rnns/) for attention as a general interface.
