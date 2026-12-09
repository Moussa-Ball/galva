---
title: One dial
description: The simplest learning machine in the world — one dial that turns itself toward the truth. Understand this and you understand deep learning.
---

> **Part 2 — lesson 1.** This is the most important lesson in the academy. Everything in AI — every model, every breakthrough, every headline — is this lesson, scaled up.

## The game of hotter and colder

Two children play a game. One hides an object; the other searches blindfolded, guided only by shouts of *"hotter!"* or *"colder!"*. The searcher never sees the object — yet finds it every time, because the feedback tells her which direction is progress.

**That game is the entire secret of machine learning.** A learning machine never knows the truth directly. It only ever knows whether it just got hotter or colder — and it walks in the hotter direction, millions of times, until it arrives.

Let us build the smallest machine that learns. Not a metaphor — a real one, in twenty lines.

## The problem

The machine has **one dial** — a number called `w`. Its only ability: multiply its input by `w`. We show it examples of the truth: when the input is 1, the answer should be 2; when 2, it should be 4; when 3, then 6; when 4, then 8.

No human tells the machine the rule. Can it discover — alone — that the dial should sit at 2?

```galva
w = randn([dimIn: 1, dim: 1], seed: 1) * 0.5
print("initial w: {w.item()}")

xs = tensor([[1], [2], [3], [4]], axes: [batch: 4, dimIn: 1])
ys = tensor([[2], [4], [6], [8]], axes: [batch: 4, dim: 1])

lr = 0.1
for step in 1..60 {
  pred = xs.dot(w, over: [dimIn])
  diff = pred - ys
  loss = mean(diff * diff, over: [batch, dim])
  loss.backward()
  w = w.descend(lr)
  if step % 20 == 0 {
    print("step {step}: loss {loss}, w is now {w.item()}")
  }
}

print("final w: {w.item()}")
```

```
initial w: 2.622725486755371
step 20: loss 0.0000, w is now 2.0000007152557373
step 40: loss 0.0000, w is now 2
final w: 2
```

The dial started at 2.62 — close to 2 but wrong, randomly chosen. Then the loop ran. And the dial **turned itself** to exactly 2.

Nobody wrote `w = 2` anywhere. The machine found the truth by itself. Read that again — this is the fact that the entire AI industry is built on.

## The anatomy — five organs, forever

Look at the loop body. These five lines appear, in this order, in *every training loop on Earth* — GPT, diffusion models, everything. They have names. Learn them now and you can read any research paper:

<div class="dissect">
<div class="dissect-row"><div class="dissect-code">pred = xs.dot(w, over: [dimIn])</div><div class="dissect-note"><strong>Forward.</strong> The machine makes its current guess: multiply each input by the dial. Four guesses at once — this is the dot product you already know.</div></div>
<div class="dissect-row"><div class="dissect-code">diff = pred - ys</div><div class="dissect-note"><strong>The error.</strong> Compare each guess to the truth: how far off? Positive means too high, negative too low.</div></div>
<div class="dissect-row"><div class="dissect-code">loss = mean(diff * diff, over: [batch, dim])</div><div class="dissect-note"><strong>The loss.</strong> Square the errors (negative or positive, wrong is wrong — and big errors hurt extra), average into one number. The loss is the machine's thermometer: exactly how wrong it is right now. Lower means hotter.</div></div>
<div class="dissect-row"><div class="dissect-code">loss.backward()</div><div class="dissect-note"><strong>Backward.</strong> The miracle move. The machine walks the computation backwards and answers: <em>for the dial w — if you had been slightly higher, would the loss have been lower or higher, and by how much?</em> That answer is the <strong>gradient</strong>: the direction of "hotter". Every dial in the machine gets one.</div></div>
<div class="dissect-row"><div class="dissect-code">w = w.descend(lr)</div><div class="dissect-note"><strong>The step.</strong> Turn the dial a little against the gradient — the way that makes the loss go down. How big a turn? <code>lr</code>, the <em>learning rate</em>: here, a cautious tenth. Then loop. Then loop again.</div></div>
</div>

Forward, error, loss, backward, step. **Five organs, forever.** When you hear that training GPT took weeks on ten thousand GPUs — this is what those weeks were. This loop, with a bigger machine inside and more data, nothing else. You are not reading a toy version of the real thing. You are reading the real thing, at a size where it fits on one screen.

## The two questions everyone asks

**Why the square?** Try removing it: errors of +2 and −2 would cancel in the average, and the machine would think it is perfect while being wrong twice. Squaring says: every error costs, and big errors cost disproportionately. Choosing exactly *how wrong is wrong* is a real design decision — it is called the loss function, and Part 4 returns to it.

**Why small steps?** Because the gradient is local information — the slope *here*. Blindfolded on a mountainside, you know which way is downhill where you stand; you do not know where the valley is. Small steps, re-asking the direction each time, is the only safe descent. Step too big and you leap over the valley and up the other side — you will watch a network do exactly that in Part 4's debugging lesson.

## Try it yourself

Change the truths: make `ys` three times the inputs. The machine will find 3, alone, the same way. Then set `lr` to 5.0 and watch the loss explode — the machine leaping over the valley forever. Congratulations: you have now both trained a model and *failed* to train one. Both skills are essential, and you just acquired them on purpose.

**Next: [XOR — the first real network](/academy/learning/xor/), where one dial is no longer enough.**
