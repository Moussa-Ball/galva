---
title: Functions and closures
description: fn declares a function, => makes a closure — closures capture their variables by reference and compile to native code.
---

Functions are ordinary values in Galva. `fn` declares a named function; `=>` creates an anonymous one you can store, pass and return.

> **Status — available in both engines.** Everything on this page runs in the reference
> interpreter and compiles to native code, byte-exact — the examples below are the very
> programs the parity test suite runs.

```galva
fn add(a, b) {
  return a + b
}

fn scale(x, by = 2) = x * by   // single-expression function

double = x => x * 2            // anonymous function
apply = (f, x) => f(x)         // functions take functions
print(apply(double, 21))       // 42
```

## Closures capture by reference

A closure sees the variables of its enclosing scope — not a copy of their values at creation time, but the variables themselves. Reassign the variable, and the closure sees the new value:

```galva
x = 10
f = y => x + y
print(f(1))   // 11
x = 20
print(f(1))   // 21 — same closure, updated capture
```

## Closures escape their frame

A closure returned from a function keeps its captured variables alive. This is how you write a counter, a memoizer or a training callback:

```galva
fn counter(start) {
  n = start
  f = step => n + step
  return f
}
c = counter(100)
print(c(1))   // 101
print(c(2))   // 102
```

`n` no longer exists in any scope you can name, yet it lives on inside `c` — exactly once, shared by every call. Captures are references, so the cost of making a closure never depends on the size of what it captured, tensors included.

Lambdas are single expressions. When you need more than one, write a `fn` and take its name — both forms are the same kind of value.
