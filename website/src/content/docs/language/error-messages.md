---
title: Error messages
description: Galva errors explain what went wrong, why, and how to fix it — in plain sentences, with your code underlined.
---

An error message is part of the language design, not an afterthought. Galva errors follow a fixed shape:

1. **What** went wrong, in one plain sentence.
2. **Where**, with the exact code underlined.
3. **Why** the compiler thinks so — the chain of reasoning.
4. **How** to fix it, when a likely fix exists.

```text
error: these shapes don't fit together

  12 |   q, k = rope(q, k)
     |                ^^^^^^^^^
     rope expects headDim = 64, but k has headDim = 80

  why: k comes from `qkv.split` on line 9
  fix: check `headDim` in your config
```

## Errors you already meet today

The parser reports problems in this style right now. Small kindnesses are built in — write a semicolon out of habit and the compiler does not scold you, it helps:

```text
error[E0202]: semicolons are not needed in Galva — remove the `;`
  --> example.gva:1:6
   |
 1 | x = 1;
   |      ^ not needed
```

Try it yourself after [building from source](/getting-started/installation/): `galva check` on any `.gva` file.

## E0110 — a value that may be none

**Status: Available** in `galva check`.

`none` is the only absence of value in Galva. When a variable can still be `none` where you use it, the checker stops you before the program runs. It shows the line where the `none` comes from:

```galva
ready = true
lr = none
if ready { lr = 0.1 }
step = lr * 2
```

```text
error[E0110]: `lr` may be none here — check it before using it
  --> train.gva:4:8
    |
  2 | lr = none
    |      ---- none comes from here
  4 | step = lr * 2
    |        ^^ arithmetic needs a value
    |
 why: on at least one path to this line, `lr` is still none
 fix: check it first with `if lr != none { … }`, or give a default with `lr ?? fallback`
```

Two fixes:

- check the value: inside `if lr != none { … }`, `lr` is a number. `if lr == none { return }` works too, and after it `lr` is a number;
- give a default: `step = (lr ?? 0.01) * 2`.

The checker follows every path through `if`, loops, `and` and `or`. Comparing with `==` or `!=`, `??`, assigning, passing as an argument and printing are always allowed. Arithmetic, comparisons such as `<`, member access, indexing and calling need a real value. One current limit: when you pass `none` to a function, the parameter is not checked inside the function body yet.

## E0111 and E0112 — units of measure

**Status: Available** in `galva check`.

Numbers can carry physical units — `20ms`, `-65mV`, `16kHz`, `5Nm`. The checker knows what they mean, so a mistake is caught before running, not when it reaches the hardware:

```galva
tau = 20ms
rest = -65mV
t = tau + rest
```

```text
error[E0112]: these units don't fit together — you cannot add time and voltage
  --> neuron.gva:3:5
    |
  3 | t = tau + rest
    |     ^^^ this is time
  3 | t = tau + rest
    |           ^^^^ this is voltage
    |
 why: units are checked at compile time so a wrong one never reaches the hardware
 fix: give both sides the same unit, or check which quantity you actually meant
```

The rules are the physics. Addition, subtraction and comparisons need the same dimension — `tau + 5ms` and `tau < 1s` are fine, whatever the prefix. Multiplication and division compose freely: `5mV / 20ms` is a `V/s`. A bare number has no dimension, so `tau + 5` is an error — write the unit you mean. A suffix the checker does not know (`5xyz`, or a prefix alone like `5M`) is error E0111. The known units: `s`, `m`, `kg`, `A`, `K`, `V`, `Ohm`, `F`, `S`, `Hz`, `N`, `rad`, `deg`, with the SI prefixes `n u m k M G` — and case matters: `s` is the second, `S` the siemens.

One current limit: units are checked, not yet run — programs using them execute when the brain-inspired runtime lands.

## Where this goes next

As the type checker and the learning-aware debugger land, the same voice explains shape mismatches, unit errors (`20ms + 5mV` is a compile error), NaN origins and gradient pathologies — always in plain sentences, always with the fix next to the problem.
