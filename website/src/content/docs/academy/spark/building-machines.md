---
title: Building machines
description: Functions — machines you build once inside the big machine, the unit of all large programs.
---

> **Part 0 — lesson 4.** Programs remember and repeat. Now the deepest idea in all of programming: building your own tools.

A machine shop does not rebuild the lathe every morning. The lathe was built once, carefully, and now it is *used* — thousands of times, without anyone remembering what is inside it. The builder thinks: metal goes in here, a shaped part comes out there.

A **function** is a machine you build inside the big machine. Values go in through the parameters. A result comes out. And once it exists, you use it by name, without remembering how it works inside — exactly like the lathe.

```galva
fn triple(x) {
  return x * 3
}

print(triple(7))
print(triple(100))

fn hypotenuse(a, b) {
  return (a * a + b * b) ** 0.5
}

print(hypotenuse(3, 4))

square = x => x * x
print(square(9))
```

```
21
300
5
81
```

## Dissecting it

<div class="dissect">
<div class="dissect-row"><div class="dissect-code">fn triple(x) {</div><div class="dissect-note"><code>fn</code> announces: <em>here is a new machine</em>. <code>triple</code> is its name — the label on the casing. <code>(x)</code> is the input slot: whatever value is fed in will be known as <code>x</code> inside. The braces hold the machine's guts.</div></div>
<div class="dissect-row"><div class="dissect-code">return x * 3</div><div class="dissect-note"><code>return</code> is the output chute. Whatever value follows it is what the machine delivers back to whoever uses it — and the machine stops there.</div></div>
<div class="dissect-row"><div class="dissect-code">triple(7)</div><div class="dissect-note">Using the machine is a <strong>call</strong>: feed 7 into the slot. Inside, x becomes 7, the guts compute 21, and 21 comes out — as if <code>triple(7)</code> had been 21 all along. Two lines later it is fed 100. The guts did not change; the machine was built once.</div></div>
<div class="dissect-row"><div class="dissect-code">fn hypotenuse(a, b)</div><div class="dissect-note">Machines can have several input slots. <code>**</code> is the power operator — squaring and the square root in one expression. Note what you just did without noticing: you used a 2500-year-old theorem as a <em>component</em>. That is what functions are for.</div></div>
<div class="dissect-row"><div class="dissect-code">square = x => x * x</div><div class="dissect-note">A shorter spelling for a machine whose guts are a single expression: <em>the machine that takes x and gives back x times x</em>. Same object, lighter packaging — it fits in a box like any other value.</div></div>
</div>

## Why this is the other half of AI

Here is a secret the industry rarely states plainly: **a neural network is a function**. Not similar to one — literally one. Values go in (an image, a sentence), a value comes out (a label, the next word). GPT is a function. Every model you have ever heard of is a function.

What makes it special is only this: a normal machine's guts are written by a human, while a neural network's guts — millions of numeric dials — are *adjusted by a loop*. But the shape is the shape you just learned. Input slots, guts, output chute. When Part 3 shows you attention, convolutions, diffusion: machines built from machines built from machines, all the way down to arithmetic.

## Try it yourself

Write a machine `celsiusToFahrenheit` — multiply by 9/5, add 32 — and use it on a few temperatures. Then the real exercise: write a machine that uses *another of your machines* inside its guts. You have just invented composition, the way every large program — and every large model — is actually built.

**Next: [decisions](/academy/spark/decisions/) — teaching the machine to choose.**
