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

<!-- galva: error E0110 -->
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

<!-- galva: error E0112 -->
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

At runtime a quantity is a plain float in SI base units — `20ms` is `0.02` seconds, `-65mV` is `-0.065` volts, and `print` shows the number. The check has already happened at compile time, so nothing is re-verified while running. To print a quantity in words, divide it back: `tau / 1ms` is the plain ratio twenty for twenty milliseconds. What does not exist yet is the brain-inspired syntax that uses these quantities — `neuron`, `simulate` — which is milestone M9, in progress.

## E0113 and E0114 — type annotations that mean what they say

**Status: Available** in `galva check`.

Type annotations are optional in Galva — but when you write one, it is a contract. Callers must honor it, and the body of the function may rely on it. A mistake is caught before running:

<!-- galva: error E0113 -->
```galva
fn decay(dt: ms) = dt
step = decay(5mV)
```

```text
error[E0113]: this argument does not honor the annotation
```

The checker reads `bool`, `text`, the integer and float types, units (`ms`, `Nm`, `kHz`), `list<T>`, tensor types (`[tokens, dim]` — the axis names are the contract, sizes stay free unless you pin one with `[dim: 64]`), and `T?` for a value that may be absent. An integer is accepted where a float is annotated; nothing else converts silently. Return types are checked against every `return` and trusted at call sites, so a library is verified even before anyone calls it. Writing a type that does not exist — `x: tex` — is error E0114, with the spelling it could not resolve.

Annotations are compile-time only: neither engine checks anything again at run time, so they cost nothing in the compiled binary.

## Where this goes next

As the type checker and the learning-aware debugger land, the same voice explains shape mismatches, unit errors (`20ms + 5mV` is a compile error), NaN origins and gradient pathologies — always in plain sentences, always with the fix next to the problem.

## E0001 — a character Galva does not know

**Status: Available** in `galva check`.

The very first thing the lexer does is read characters. When one cannot start any Galva token — an operator from another language, a stray symbol — it is reported exactly where it sits:

<!-- galva: error E0001 -->
```galva
x = 1
~
```

```text
error[E0001]: unexpected character `~`
  --> unexpected-character.gva:3:1
    |
  3 | ~
    | ^
```

## E0002 — text that never closes

**Status: Available** in `galva check`.

A string opened with `"` must be closed on the same line. If the line ends first, the lexer stops there rather than guessing:

<!-- galva: error E0002 -->
```galva
x = "the string never closes
```

```text
error[E0002]: this text is never closed
  --> unterminated-string.gva:2:5
    |
  2 | x = "the string never closes
    |     ^^^^^^^^^^^^^^^^^^^^^^^^
```

## E0003 — a comment that never closes

**Status: Available** in `galva check`.

`//` ends at the line, but `/* … */` must be closed. If the file ends first, the error points at the whole unclosed span:

<!-- galva: error E0003 -->
```galva
x = 1 /* this comment never closes
```

```text
error[E0003]: this comment is never closed
  --> unclosed-comment.gva:2:7
    |
  2 | x = 1 /* this comment never closes
    |       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
```

## E0004 — C operators out of habit

**Status: Available** in `galva check**.

`!`, `&` and `|` are muscle memory from C-family languages. Galva uses words — `not`, `and`, `or` — and the lexer says so instead of just failing:

<!-- galva: error E0004 -->
```galva
x = !true
```

```text
error[E0004]: unexpected `!` — in Galva, write `not` instead
  --> c-bang-operator.gva:2:5
    |
  2 | x = !true
    |     ^
```

## E0010 — `export` and annotations belong to declarations

**Status: Available** in `galva check`.

`export` marks a declaration visible outside its module, and annotations declare types. Both only make sense on a declaration (`fn`, `const`, a module binding) — put them anywhere else and the parser says why:

<!-- galva: error E0010 -->
```galva
export x = 1
```

```text
error[E0010]: `export` and annotations only apply to declarations
  --> export-non-declaration.gva:2:8
    |
  2 | export x = 1
    |        ^
```

## E0011 — the shape of a line

**Status: Available** in `galva check`.

The parser reads a line and expects a certain shape — a name, a value, an operator. When the next token cannot be what it must be, it says what it expected and what it found instead:

<!-- galva: error E0011 -->
```galva
x = = 2
```

```text
error[E0011]: expected a value, but found `=`
  --> unexpected-token.gva:2:5
    |
  2 | x = = 2
    |     ^ here
```

## E0012 — semicolons are not needed

**Status: Available** in `galva check`.

A semicolon is not an error to scold — it is a habit to catch. Galva ends statements at the line, so the compiler points at the `;` and tells you to remove it:

<!-- galva: error E0012 -->
```galva
x = 1;
```

```text
error[E0012]: semicolons are not needed in Galva — remove the `;`
  --> semicolon.gva:2:6
    |
  2 | x = 1;
    |      ^ not needed
```

## E0101 — a name that is not in scope

**Status: Available** in `galva check`.

Using a name that was never defined is the most common mistake in any language. The checker reports it — and when a defined name is close, it suggests it:

<!-- galva: error E0101 -->
```galva
volts = 9
print(vlot)
```

```text
error[E0101]: there is no `vlot` in scope
  --> undefined-name.gva:3:7
    |
  3 | print(vlot)
    |       ^^^^ not defined here or anywhere visible
    |
 fix: did you mean `log`?
```

## E0201 — shapes that do not fit

**Status: Available** in `galva check`.

When two tensors meet in an operation — a dot contraction, a broadcast — the checker compares the named axes before anything runs. If the same axis name means two different sizes, that is the error:

<!-- galva: error E0201 -->
```galva
tokens = 2
dimIn = 3
dim = 4
x = randn([tokens: 2, dimIn: 3])
w = randn([dimIn: 5, dim: 4])
y = x.dot(w, over: [dimIn])
```

```text
error[E0201]: these shapes don't fit together: axis `dimIn` is 3 on one side and 5 on the other
  --> dot-size-mismatch.gva:7:5
    |
  7 | y = x.dot(w, over: [dimIn])
    |     ^^^^^^^^^^^^^^^^^^^^^^^ in this contraction
```

Because the axis is named, the message names the disagreement — no counting dimensions on your fingers.

## E0202 — reducing an axis that is not there

**Status: Available** in `galva check`.

Reductions — `mean`, `sum`, `dot` — consume an axis by name. Naming one the tensor does not have is caught before running:

<!-- galva: error E0202 -->
```galva
tokens = 2
x = randn([tokens: 2])
y = mean(x, over: bogus)
```

```text
error[E0202]: this tensor has no `bogus` axis
  --> mean-missing-axis.gva:4:5
    |
  4 | y = mean(x, over: bogus)
    |     ^^^^^^^^^^^^^^^^^^^^ reduced here
```

## E0203 — two axes with the same name

**Status: Available** in `galva check`.

In Galva the name *is* the axis — two directions called `dim` make every later reference ambiguous, so the checker refuses the shape itself and suggests the fix it means:

<!-- galva: error E0203 -->
```galva
dim = 2
x = randn([dim: 2, dim: 3])
```

```text
error[E0203]: two axes named `dim` — in Galva the name is the axis, so a duplicate makes every reference ambiguous
  --> duplicate-axis.gva:3:5
    |
  3 | x = randn([dim: 2, dim: 3])
    |     ^^^^^^^^^^^^^^^^^^^^^^^ in this shape
    |
 fix: give the second axis its own name — for a square weight matrix, write `[dimIn, dim]` and contract over `dimIn`
```

Every program above lives in `tests/wrong/`, where the test suite pins each diagnostic end to end — so what you just read is what the compiler actually prints.

## E0115 — a module that does not exist

**Status: Available** in `galva check`.

`use` paths resolve statically, so a missing module is a compile-time error — never silence, never a surprise at run time:

<!-- galva: error E0115 -->
```galva
use galva.convolucion
```

```text
error[E0115]: there is no module `convolucion`
  --> typo.gva:1:1
    |
  1 | use galva.convolucion
    | ^^^^^^^^^^^^^^^^^^^^^ unknown module
    |
 why: module paths must resolve to a file the checker can read — see SPEC §15
 fix: check the spelling — the search looked for std/ modules walking up from the importing file
```

`use galva.nn` loads one standard module; `use galva` bare is the prelude — the whole standard library, every module, exactly as if each line were written out.

## E0116 — a malformed tensor constructor

**Status: Available** in `galva check`.

`tensor(values, axes: …)` is statically checkable end to end — so a malformed call never reaches execution:

<!-- galva: error E0116 -->
```galva
n = 2
grid = tensor([[1, 2]], axes: [n + 1])
```

```text
error[E0116]: `axes:` entries are axis names
  --> probe.gva:2:32
    |
  2 | grid = tensor([[1, 2]], axes: [n + 1])
    |                                ^^^^^ not an axis name
    |
 why: an entry is either a bare word naming the axis after its size variable, or a labeled size
 fix: write `[batch, dim]` with variables, or `[n: 3]` with a literal size
```

Arguments are named in Galva — the constructor takes one positional data argument and a named `axes:` list, in both engines alike.

## E0300 — errors that can only appear at run time

**Status: Available** in `galva run`.

The checker's law is *never a false positive*: when a shape or value is genuinely unknown until execution, it stays silent at `galva check`. The price of that honesty is that a few errors can only be caught by running — and they arrive with the same shape as every other diagnostic:

<!-- galva: run-error E0300 -->
```galva
x = 1 / 0
print(x)
```

```text
error[E0300]: division by zero — the right side is 0
  --> division-by-zero.gva:2:5
    |
  2 | x = 1 / 0
    |     ^^^^^
```


## E0301 — outside the native compilation subset

**Status: Available** in `galva build`.

`galva run` is the reference interpreter: when a program is valid Galva, it runs it. The native compiler is catching up slice by slice, so a correct program can still use a surface the native backend does not compile yet. E0301 is that honest refusal — never a guess, never a silent change of meaning. It is not an error in the program itself.

This program checks and runs, but object interpolation is outside the compiled subset today:

<!-- galva: build-error E0301 -->
```galva
obj = {name: "galva"}
print("hello {obj}")
```

```text
error[E0301]: interpolating an object is not in the compiled subset yet
  --> probe.gva:2:7
    |
  2 | print("hello {obj}")
    |       ^^^^^^^^^^^^^ here
```

The fix depends on the goal: run the program with `galva run`, or rewrite that one expression with operations the native backend already compiles. As native compilation covers more of the language, this page's example is updated by the test suite — a sample that starts compiling cannot keep its `build-error` marker.
