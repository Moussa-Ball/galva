---
title: Decisions
description: Booleans and branches — the moment programs stop being rigid, and the atoms of all machine logic.
---

> **Part 0 — lesson 5.** Programs remember, repeat, and build tools. Last piece of the foundation: programs that *choose*.

Everything so far has been a straight railway: orders executed one after another, no deviation. Real machinery needs a switch — a track that splits, and a rule for which way to send the train.

The split is `if`. The rule is a **boolean**: a value that is either `true` or `false`, nothing else. Booleans are the atoms of all machine logic — every decision every computer has ever made, including the ones inside GPT, reduces to comparisons producing these two values.

```galva
temperature = 38
if temperature > 37.5 {
  print("fever")
} else {
  print("normal")
}

raining = true
cold = false
if raining and not cold {
  print("light rain jacket")
}

for i in 1..=15 {
  if i % 15 == 0 {
    print("fizzbuzz")
  } else if i % 3 == 0 {
    print("fizz")
  } else if i % 5 == 0 {
    print("buzz")
  } else {
    print(i)
  }
}
```

```
fever
light rain jacket
1
2
fizz
…
fizzbuzz
```

## Dissecting it

<div class="dissect">
<div class="dissect-row"><div class="dissect-code">if temperature > 37.5 {</div><div class="dissect-note">The comparison <code>&gt;</code> produces a boolean. If it is <code>true</code>, the first body runs; otherwise the <code>else</code> body runs. Never both. The machine evaluates the question once and commits to one track.</div></div>
<div class="dissect-row"><div class="dissect-code">raining and not cold</div><div class="dissect-note"><code>and</code> is true only if both sides are true; <code>not</code> flips a boolean. These tiny operators are the Boolean algebra computers were literally built from — the physical wiring, before software existed.</div></div>
<div class="dissect-row"><div class="dissect-code">i % 15 == 0</div><div class="dissect-note"><code>%</code> is the remainder of the division. If the remainder is zero, i divides cleanly. Note <code>==</code> with two signs asks a <em>question</em> — is it equal? — while <code>=</code> with one sign gives an <em>order</em> — store. Confusing them is the classic first mistake, now you will not make it.</div></div>
<div class="dissect-row"><div class="dissect-code">else if i % 3 == 0</div><div class="dissect-note">Switches can chain: the machine tries the questions in order and takes the first track that answers true. Order matters — test 15 before 3, or the fizzbuzz case never fires. The machine will not warn you: the program is <em>valid</em>, just wrong. Your first lesson in the difference.</div></div>
</div>

## The foundation is complete

Step back. Five lessons, and you now hold every ingredient of every program ever written:

- **values** — numbers, text, booleans
- **boxes** — remembering under a name
- **loops** — tireless repetition
- **machines** — reusable tools built from tools
- **switches** — decisions

There is no sixth ingredient. Operating systems, browsers, game engines, GPT — all of it is these five, arranged with patience. What remains is not more machinery, but more *imagination about what to arrange* — and that is exactly where AI begins.

## Try it yourself

Write the machine `grade(score)` that returns `"excellent"` above 80, `"pass"` above 50, `"fail"` below — then run it in a loop over a list of scores. You have just written a **classifier**: a machine that sorts inputs into categories. Remember the shape. In Part 3, a neural network will turn out to be a classifier too — except its decision rule will not be written by you, but *learned*.

**Next: [Part 1 — everything becomes numbers](/academy/current/everything-becomes-numbers/). The spark is lit; now, the current.**
