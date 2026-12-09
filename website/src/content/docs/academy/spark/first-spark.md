---
title: The first spark
description: What a program actually is — instructions a machine follows exactly — and your first real Galva program.
---

> **Part 0 — lesson 1.** No experience needed. This is the very beginning.

In 1780, in Bologna, Luigi Galvani touched the leg of a dead frog with two different metals — and the leg kicked. Something invisible had crossed the gap between metal and flesh. He had no idea what it was. He only knew that *something had obeyed*.

You are in the same position right now. You are about to make a machine do something, and you do not yet need to know how it works inside. You only need to know how to speak to it.

## What a program is

A computer is the most literal servant ever built. It does exactly what you write, in exactly the order you write it, at inhuman speed, without ever getting bored, tired, or creative. A **program** is simply the list of orders you hand it.

That is both the good news and the bad news. The good news: there is no magic, ever. If the machine did something, it is because an instruction told it to. The bad news, at first: the machine cannot guess what you *meant*. It only knows what you *wrote*.

Here is your first program. Every character is real — this exact file lives in the Galva repository and the compiler's own test suite runs it:

```galva
print("The spark is lit.")

print(2 + 3)
print(10 * 4)
print(7 / 2)

print("Galva" + " " + "is awake")
```

Run it — after [installing Galva](/getting-started/installation/) — with:

```bash
galva run examples/academy/00-first-spark.gva
```

```
The spark is lit.
5
40
3.5
Galva is awake
```

## Dissecting it, line by line

<div class="dissect">
<div class="dissect-row"><div class="dissect-code">print("The spark is lit.")</div><div class="dissect-note"><code>print</code> is an order: <em>show this</em>. The quotes mark a piece of <strong>text</strong> — letters to be taken literally, not instructions to execute. Without quotes, the machine would try to understand <code>The</code> as a command, and fail.</div></div>
<div class="dissect-row"><div class="dissect-code">print(2 + 3)</div><div class="dissect-note">No quotes this time, so the machine <em>evaluates</em> before printing. Numbers are values, and arithmetic is exactly what you expect. The machine computes 5, then shows 5.</div></div>
<div class="dissect-row"><div class="dissect-code">print(7 / 2)</div><div class="dissect-note">Division gives the exact answer: <code>3.5</code>. Galva does not throw away the half — numbers are numbers, whole or not.</div></div>
<div class="dissect-row"><div class="dissect-code">print("Galva" + " " + "is awake")</div><div class="dissect-note"><code>+</code> on text does not add — how do you add a letter? It <em>joins</em>. The middle piece is a space in quotes, because without it the words would collide: <code>Galvais awake</code>. The machine does not insert spacing for you. It does exactly what you wrote, remember?</div></div>
</div>

## The one idea to keep

Everything in this academy — tensors, gradients, transformers, all of it — is built from what you just saw: **values** (numbers, text), **operations** on values, and **orders** given one after another. There is nothing else. AI is arithmetic arranged with intent, and arithmetic started for you today.

## Try it yourself

Change the program. Break it, even — remove a quote and watch the machine complain. That complaint is not an obstacle: it is the machine telling you precisely what it failed to understand, and where. Galva's error messages are designed to be read. Reading them is a skill you will use for the rest of your life in AI.

**Next: [labeled boxes](/academy/spark/labeled-boxes/) — how programs remember things.**
