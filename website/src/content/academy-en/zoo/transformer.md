---
title: The transformer, assembled
description: The machine behind GPT — assembled from parts you already know, dissected from a real Galva program that trains on Shakespeare.
part: 3
order: 6
---


In the repository lives `examples/tiny-gpt.gva`: a small but real GPT — embeddings, multi-head causal attention, two transformer blocks, the Adam optimizer — that trains on actual Shakespeare and then writes its own. It is small because it must train in minutes. But nothing essential is missing: **the large machines are this machine with more layers, wider grids, and longer training.** The test suite runs it and compares it byte-for-byte across two engines. Here is its skeleton:

```galva
fn forward(inputIds) {
  posIds = iota([tokens])
  x = gather(tokEmbed, inputIds, over: vocab) + gather(posEmbed, posIds, over: tokens)
  x = block(x, ps1)
  x = block(x, ps2)
  return rmsNorm(x).dot(wout, over: [dim])
}
```

<div class="dissect">
<div class="dissect-row"><div class="dissect-code">x = gather(tokEmbed, inputIds, over: vocab) + gather(posEmbed, posIds, over: tokens)</div><div class="dissect-note"><strong>Meaning plus position.</strong> The sentence becomes coordinates — the embedding lookup you know. But attention itself is blind to order: to it, a sentence is a bag of words. So each position gets its <em>own</em> learned coordinates, added to the word's. "Dog bites man" and "man bites dog" now differ — position is information, learned like everything else.</div></div>
<div class="dissect-row"><div class="dissect-code">x = block(x, ps1)</div><div class="dissect-note"><strong>The transformer block</strong> — the unit of repetition. GPT-2-small is this block twelve times; large machines, dozens. What is inside? You already know: attention, then a small feed-forward committee, and one crucial detail below.</div></div>
<div class="dissect-row"><div class="dissect-code">return rmsNorm(x).dot(wout, over: [dim])</div><div class="dissect-note"><strong>Reading out.</strong> Final coordinates are dotted with a table of output weights — one column per word in the vocabulary — producing a score for every possible next word. The highest score is the machine's guess. That is all text generation ever is: this line, repeated, feeding each guess back as the next input.</div></div>
</div>

## Inside the block

```galva
fn block(x, ps) {
  wq, wk, wv, wo, wA, bA, wB, bB = ps
  x = x + causalAttention(x, wq, wk, wv, wo, heads, headDim, tokens)
  x = x + feedForward(x, wA, bA, wB, bB)
  return x
}
```

<div class="dissect">
<div class="dissect-row"><div class="dissect-code">x = x + causalAttention(…)</div><div class="dissect-note"><strong>The residual — the single most important character in deep learning.</strong> That little <code>+</code> means: the output is the input <em>plus</em> what attention found. The layer adds refinements instead of replacing. Why does this matter? Remember the backward walk — in a hundred-layer machine the hotter-and-colder signal degrades over distance. The residual is a highway running alongside the layers, letting the signal travel the full depth untouched. This one-character idea, from 2015, is the reason deep machines train at all. When the exam question is "why do transformers work", half the honest answer is arithmetic you can now point at.</div></div>
<div class="dissect-row"><div class="dissect-code">x = x + feedForward(…)</div><div class="dissect-note"><strong>Think, then converse, then think.</strong> Attention is the conversation — words exchanging meaning. The feed-forward network is each word's private reflection: a small committee (the XOR machine, exactly) applied to each position alone. Conversation, reflection, repeat — that rhythm is the entire architecture.</div></div>
</div>

## What training does here

The machine starts knowing nothing — random embeddings, random everything. Then the loop you own runs: forward, error, loss, backward, step, two thousand times on real Shakespeare. And inside, geography forms: the embedding table becomes a map of Elizabethan English; attention heads specialize — some track grammar, some position, some rhyme of meaning; the blocks layer abstractions the way the cat-vision assembly line did. Then the machine writes, and it writes *in Shakespeare's cadence* — not because anyone encoded Shakespeare, but because hotter-and-colder, applied long enough, carves style into numbers.

That is the transformer. Not a mystery — a composition: embeddings you understand, attention you have read, committees you have trained, residuals you can point at, a loop you own. When the industry says "scale is all you need", it means: this exact machine, bigger. You now know precisely what claim is being made, and you are entitled to your own opinion about it — you have earned one.

## Try it yourself — really

Run it: `cargo run --release -p galva-cli -- run examples/tiny-gpt.gva` (the corpus downloads with a script in the repo). Watch the loss fall. Read the generated text. Then change something — double `hidden`, remove a block — and run again. You are no longer studying the transformer. You are experimenting on it, which is the job.

**Next: the rest of the zoo — [convolution](/academy/zoo/convolution/), [diffusion](/academy/zoo/diffusion/), and the stranger species.**

## The papers behind this lesson

- **Vaswani et al., "Attention is all you need" ([arXiv:1706.03762](https://arxiv.org/abs/1706.03762), 2017)** — the founding document, readable end to end once you have finished this lesson.
- **Radford et al., "Improving language understanding by generative pre-training" (2018)** — the first GPT: the discovery that a transformer trained to predict the next word learns language itself.
- **Build it:** [Andrej Karpathy, "Neural networks: zero to hero"](https://karpathy.ai/zero-to-hero.html) — the celebrated free video course where you build GPT from nothing, the perfect companion to this academy. And [the annotated transformer](https://nlp.seas.harvard.edu/annotated-transformer/) — the paper explained line by line in code.
