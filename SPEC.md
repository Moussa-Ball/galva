# The Galva Language Specification

**Version:** 0.1 (draft) · **Status:** partly implemented. This document describes the whole
language, including parts that do not run yet; `ROADMAP.md` records which milestones are done.

This document is the source of truth for the language. Code, documentation and the website
follow it. Changes to it require an Architecture Decision Record (`docs/adr/`).

---

## 1. Design principles

1. **Instantly familiar, and simpler than what developers know.** Braces, dot calls, `//`
   comments and objects feel natural to anyone who has written software for the web.
   The classic traps are gone: no `this`, no `new`, no keyword choice for ordinary variables,
   no `undefined`, no implicit coercion, no semicolons.
2. **Words over symbols.** `and`, `or`, `not`, `run`, `every`, `when`, `repeat`.
3. **Names over positions.** Tensor axes, arguments and options are named. Users never write
   negative axis numbers or positional reshaping incantations.
4. **Check before running.** Types, tensor shapes, dtypes, units and devices are verified at
   compile time. Runtime checks exist only where the information truly is dynamic.
5. **Progressive power.** A beginner writes five lines. An expert writes kernels. Every
   high-level construct is defined in terms of lower-level Galva that is readable in `std/`.
6. **One obvious way** to do each thing.

## 2. The three Galva rules

Everything specific to Galva comes down to three rules. A user who knows them knows the core.

1. **An axis is named after the value that gives its size.** With `heads = 64`, the shape
   `[heads]` has one axis named `heads` of size 64. Axes are matched by name, never by
   position.
2. **`->` makes data flow.** `a -> f` means `f(a)`; `a -> f(b, c)` means `f(a, b, c)`.
3. **An object fills parameters by name.** Passing an object to a function or a layer fills
   every parameter whose name matches a field. `Attention(config)` is enough.

## 3. Lexical structure

- Source files are UTF-8, extension `.gva`.
- Comments: `// line`, `/* block */`, `/// documentation` (attached to the next item).
- **Statements end at the end of a line.** A statement continues on the next line when the
  line ends inside an open `(`, `[` or `{`, ends with a binary operator or a comma, or when
  the next line starts with `.` or `->`.
- Identifiers: letters, digits and `_`, not starting with a digit. Convention: `camelCase`
  for values and functions, `PascalCase` for layers, models, neurons and agents,
  `UPPER_CASE` for constants.

Reserved keywords:

```
fn layer model neuron agent kernel use export const
if else for in while repeat as break continue return
run every when each parallel
and or not true false none
```

`network` is deliberately **not** a keyword: it is an ordinary standard-library function
(see §12), so user code may define its own networks under that name.

### Literals

| Kind | Examples |
|---|---|
| Integer | `42`, `1_000_000`, `0xff`, `0b1010` |
| Float | `3.14`, `1e-5`, `3e-4` |
| With unit | `20ms`, `-65mV`, `16kHz`, `10MOhm`, `5Nm`, `0.5rad` |
| Percent | `10%` (equal to `0.1`, dimensionless) |
| Text | `"hello"`, `"loss {loss}"` (interpolation), `"\{literal braces\}"` |
| Boolean / absence | `true`, `false`, `none` |
| Range | `0..10` (end excluded), `0..=10` (end included), `1e-4..1e-2` |
| List | `[1, 2, 3]` |
| Object | `{ vocab: 32000, dim: 512 }`, shorthand `{ dim }` for `{ dim: dim }` |

## 4. Values and variables

```galva
count = 0               // declares count
count = count + 1       // reassigns it
count += 1              // compound assignment: += -= *= /=
const MAX_STEPS = 1000  // cannot be reassigned
a, b = pair()           // destructuring
```

- `name = value` declares `name` in the current block if it does not exist in an enclosing
  block, and reassigns it otherwise.
- The compiler warns when a variable is assigned and never read (this catches typos), and
  errors when a `const` is reassigned.
- `none` is the only absence of value. A value that may be absent has an optional type
  (`text?`) and must be checked before use: `if name != none { … }` or `name ?? "default"`.
  `x == none` and `x != none` work on every value. They are presence checks, never
  elementwise tensor comparisons.

### 4.1 `none` safety

The type `T?` is inferred from the program's flow (ADR 0007). A variable is `T?` where
`none` reaches it on one path and a `T` on another. Where branches meet, `T` and `none`
merge into `T?`. A branch that ends in `return`, `break` or `continue` does not reach the
merge. A loop body may run zero times.

Checks narrow plain variables. In the branch where `x != none` is true, `x` is `T`. Where
it is false, `x` is `none`. `x == none` works the other way round. `not` swaps the two
cases. With `a and b`, `b` is checked with `a` true; with `a or b`, `b` is checked with
`a` false. `x ?? d` is `T` when `x` is `T?`.

```galva
best = none
for x in scores {
  if best == none or x > best { best = x }   // `or` narrows: best is a number on the right
}
print(best ?? 0)

fn first(xs) {
  if len(xs) == 0 { return none }
  return xs[0]
}
```

Using a value that may be `none` is a compile error (E0110). A use is: an operand of
`+ - * / % **` or of `< <= > >=`, a compound assignment, unary `-` and `not`, member
access, indexing, calling, and the right side of `in` or a `for` list. Comparing with
`==`/`!=`, `??`, assigning, passing as an argument, returning, storing, printing and
interpolating are not uses.

Only plain variables narrow. Members do not, because another reference can change them.
Bind the member to a local to narrow it. Optional types do not cross function calls yet:
when a call passes `none`, the parameter is unchecked inside the body.

## 5. Types

Type annotations are optional. When omitted, they are inferred, and the program is checked
exactly as strictly.

| Type | Meaning |
|---|---|
| `bool`, `text` | booleans, UTF-8 text |
| `i8 i16 i32 i64 u8 u32 u64` | integers |
| `f16 bf16 f32 f64`, `fp8`, `int4` (storage) | floating point and quantized types |
| `number` | default numeric literal type, resolved by inference (defaults: `i64`, `f32`) |
| `[axes] dtype` | tensor, e.g. `[tokens, dim] bf16`; dtype defaults to the enclosing precision |
| `list<T>`, `{ field: T }` | lists and objects |
| `T?` | optional |
| unit types | `ms`, `mV`, `Hz`, … see §11 |

```galva
fn norm(x: [tokens, dim] f32, eps: f32 = 1e-5) -> [tokens, dim] f32 { … }
```

### 5.1 Checked annotations

An annotation is a contract in both directions (ADR 0009). Callers must honor it; the
body may rely on it. At a call site, an argument whose type is known must be compatible —
passing `none` to a parameter that is not annotated `T?` is error E0113. Inside the body,
an annotated parameter has the annotated type, so a library is checked even before anyone
calls it. A return annotation is checked against every `return` and trusted at call sites.
Writing a type that does not exist is error E0114.

- `[tokens, dim]` matches a tensor with exactly those axis names; sizes stay free unless
  pinned (`[dim: 64]`).
- Integer annotations reject floats; float annotations accept integer literals.
- A unit annotation (`ms`, `Nm`) is the dimension of ADR 0008.
- Object types `{ field: T }` are not writable in type position yet.
- Annotations are compile-time only — neither engine checks anything at run time.

## 6. Tensors and named axes

### 6.1 Axis names

- In a shape `[a, b]`, each entry is an **axis**. If `a` is a variable holding an integer,
  the axis is named `a` and has that size (rule 1).
- An axis computed from an expression must be labelled: `[kvHeads, group: heads / kvHeads]`.
- Dynamic axes (sizes known only at runtime) get their names from data sources or
  annotations: `text(…)` yields `[batch, tokens]`, `images(…)` yields
  `[batch, height, width, channels]`. The checker reasons on them symbolically.
- In **axis positions** — inside shape brackets, after `over:`, and in `rename`, `split`,
  `merge` — a name always refers to an axis.
- Two axes with the same name must have the same size. A mismatch is a compile error.
- **A tensor can never carry two axes with the same name** — the name *is* the axis's
  identity, so a duplicate would make every reference ambiguous. `randn([dim, dim])`
  is an error in plain words, and so is renaming an axis onto an existing name.
  Square shapes use distinct names and say what they mean:
  `wq = randn([dimIn, dim])` then `x.dot(wq, over: [dimIn])`.

### 6.2 Operations align by name

- Element-wise operations (`+ - * / **`, comparisons, math functions) align axes **by name**.
  An axis present in only one operand is broadcast. Axis order in memory is the compiler's
  choice.
- Comparisons produce mask tensors: 1.0 where true, 0.0 where false. Masks combine with
  multiplication (`a and b` on masks is `a * b`) and select the same way; NaN compares
  false everywhere. No gradient flows through a comparison — it is a choice, like `argmax`.
- Reductions name the axes they remove: `sum(x, over: dim)`, `mean(x, over: tokens)`,
  `softmax(x, over: keys)`.
- `dot(a, b, over: k)` multiplies and sums over the shared axis `k`. All other shared axes
  are batch axes; all others are kept.
- `abs` applies to tensors elementwise, differentiably almost everywhere: the gradient is
  `sign(x)` away from zero and 0 at exactly zero (the standard subgradient — note
  `f32::signum(0.0)` is 1.0, so the rule branches explicitly, identically on CPU and CUDA).

### 6.3 Reshaping by name

| Operation | Meaning |
|---|---|
| `x.split(q: [a, b], k: [c])` | cut the last feature axis into named parts and shapes |
| `x.merge(a, b) as c` / `x.flat()` | join axes; `flat()` joins all but the leading data axes |
| `x.rename(tokens, keys)` | rename an axis |
| `x.pick(index)` / `x[index]` | gather along the axis the index refers to |
| `x.top(k)` | best `k` values along the last named axis, returns `{ scores, index }` |
| `x.interleaved(2)` | split an axis into even and odd elements |
| `tensor(values, axes: [batch, dim])` | explicit construction from nested lists or a list variable; entries of `axes:` are axis names — `[batch, dim]` naming each after the variable giving its size, or `[n: 3]` giving the size literally. The number of values must equal the product of the sizes. Arguments are named (§1) — the positional `axes` form is an error |
| `concat(x, y, over: tokens)` | join two tensors along a named axis: the inputs must carry the same axes in the same order, the concatenated axis may differ in size, and the output axis size is the sum. Differentiating a `concat` slices the gradient back along the same axis |

The compiler checks every operation: `split` sizes must add up, `merge` must cover existing
axes, indices must be within the axis range.

Tensors start from a shape that names its axes: `zeros([rows, cols])`, `ones(…)`,
`full([rows, cols], value: 2.0)`, `randn([rows, cols], seed: 1)`. A shape too large for the
machine is a runtime error, never a crash.

### 6.4 Convolution: sliding by name

A convolution is a sliding contraction, expressed entirely by name (ADR 0010):

```galva
x = randn([batch: 4, chan: 3, height: 28, width: 28])
w = randn([out: 16, chan: 3, height: 5, width: 5])
y = conv2d(x, w, over: chan, padding: same)
// y has axes [batch, out, height, width] — spatial axes keep their names
```

- `over:` names the contracted axis — the input channels — required, present in both
  operands with equal size, reduced completely as in `dot`.
- Every other axis shared between input and kernel **slides**: the kernel's `height` is a
  window travelling along the input's `height`. This is the one principled exception to
  the same-name-same-size rule — one direction seen at two scales, and the operation is
  the travel between them. The output keeps the axis name with its new size.
- Output size along a sliding axis: `floor((input + padding_before + padding_after − window) / stride) + 1`.
  `stride` (default 1) is an integer applied to every sliding axis. `padding` is a count
  of zero-valued positions added on both sides of every sliding axis (`padding: 2`),
  or a positional literal: `valid` — no padding, the default — or `same`, which pads
  asymmetrically per axis so the output length is exactly `ceil(input / stride)`, for
  every window size and stride.
- Leading axes the kernel does not mention (`batch`) pass through as batch dimensions.
  A kernel axis that is neither `over` nor a sliding pair is an error in plain words.
- `maxPool2d(x, window: 2)` / `avgPool2d` slide the same way without a kernel: positions
  are reduced, channels untouched; stride defaults to the window. No gradient flows
  through pooling indices — the argmax is a choice, like in comparisons.
- `conv1d` is the one-dimensional twin. `dilation: n` spreads the window taps `n` input
  positions apart — the effective span is `(window − 1) × dilation + 1` with the same
  number of taps — and `padding: causal` pushes each sliding axis's whole span to the
  past (`(window − 1) × dilation` before, zero after): the output at `t` never depends
  on input after `t`, which is the streaming property every real-time temporal
  architecture needs (ADR 0026). Causal output length is exactly `ceil(input / stride)`.
  Per-axis stride/dilation and groups are future work, explicitly — errors, not no-ops.
- `upsample(x, factor: n, over: time)` repeats every position of the named axis `n`
  times, nearest-neighbour — the decoder half of temporal architectures, paired with a
  smoothing convolution (ADR 0026). Its gradient gathers the copies. Transposed
  convolution is the alternative decoder primitive and remains future work, stated
  honestly rather than half-implemented.

### 6.5 Data sources: text and images

A data source reads files and yields tensors whose axis names are part of the
language — the contract downstream operations align on (ADR 0011):

```galva
corpus = text("shakespeare.txt")          // [tokens] — the stream, one axis
imgs   = images("mnist/train/")           // [batch, height, width, channels]
```

- `text(path)` reads a file (or every file matching a glob) as one token stream
  and yields `[tokens]`. `images(path)` reads a directory of images and yields
  `[batch, height, width, channels]`. Sizes are runtime values — dynamic axes,
  named, checked symbolically like every axis (§6.1).
- `x.batched(n)` groups examples along a leading `batch` axis; the last partial
  batch is dropped — keeping it would change downstream shapes silently.
  `x.shuffled(seed:)` permutes deterministically: same seed, same order.
- A missing file, an unreadable image, a glob that matches nothing: a runtime
  error in plain words naming the path and the reason — never `none`, never an
  empty tensor pretending to be data.

### 6.5.1 Modality axes: audio and spectra

The axis names data sources produce are the contract (§6.5). `audio` adds the
second modality under the same rule — names, not positions, never a parallel
type system (ADR 0024):

```galva
snd   = audio("drum.wav")              // [time, channels]
clips = audio("dataset/*.wav")         // [batch, time, channels]
spec  = spectrogram(snd, window: 256, hop: 128)
// spec has axes [frames, freq] wait — see below: [time, freq]
```

- `audio(path)` reads a WAV file — PCM 16-bit or IEEE-float, mono or stereo —
  and yields `[time, channels]`, with `channels` sized 1 for mono so the
  contract is uniform. A directory or glob yields
  `[batch, time, channels]`; differing sample counts are a runtime error in
  plain words — never silent truncation. Compressed or unknown encodings are
  errors naming what the file actually is.
- `spectrogram(x, window: N, hop: H)` slides a window of `N` samples along
  the `time` axis — the same sliding semantics as a convolution — and yields
  the magnitudes of `N/2` frequency bins on a new `freq` axis. The travelled
  axis keeps the name `time` at its reduced length
  `floor((time − N) / H) + 1`; every other axis passes through as batch.
  `window` must be a power of two and is required; `hop` defaults to
  `window/2`. Magnitudes only — phase is dropped, explicitly.
- `melSpectrogram(x, window: N, hop: H, bands: B, rate: R)` — the perceptual
  frequency axis of the audio literature, differentiable end to end (ADR
  0027). Same sliding windows, same Hann taper, same FFT as `spectrogram`,
  but the output is the *power* spectrum (`re² + im²` — differentiable
  everywhere, where magnitude is not at zero) contracted into `bands`
  triangular mel filters on a new `mel` axis. The filters are the
  librosa/Slaney standard, and the formula is the contract:
  `mel(f) = 2595·log10(1 + f/700)`; `bands + 2` points equally spaced in mel
  between 0 and `rate/2`; each triangle normalized by `2 / (f_{b+1} − f_{b−1})`
  in Hz. `rate:` is required, in Hz — mel is a physical scale, meaningless
  without a sample rate. The gradient flows through the transpose of the
  filterbank, the power derivative and the inverse FFT back into the waveform,
  so `mean(abs(melSpectrogram(yhat) − melSpectrogram(y)))` is a training loss —
  verified against finite differences. `spectrogram` remains the magnitude
  data-side op; the difference is named, not hidden. Users who want a
  different perceptual scale write their own filterbank as a tensor and
  contract over `freq` — the scale is userland, the machinery is general.
- Because the contract is the axis names, cross-modality nonsense needs no
  special-casing: audio fed to a `height`/`width` kernel is the same compile
  error as any missing axis.

### 6.6 Tokenizers: a model you train, like any other

A tokenizer is not a fixed table handed down from outside — it is a small model
trained on a corpus, and Galva treats it exactly that way (ADR 0013):

```galva
tok    = trainTokenizer("corpus/*.txt", vocab: 2000)
ids    = tok.encode("to be or not to be")   // [tokens] — the dynamic axis of data
stream = tok.encodeFile("corpus/*.txt")     // a whole corpus as one id stream
text   = tok.decode(ids)                     // the input back, byte for byte
```

- `trainTokenizer` starts from the character vocabulary and repeatedly merges
  the most frequent adjacent pair of pieces until the vocabulary reaches
  `vocab` — byte-pair encoding, because its training loop is honest arithmetic
  a user can read: counting pairs and merging. Fully deterministic — no seed,
  because there is no randomness: same corpus, same merges, every time.
- The result is a value — an object carrying its merge table, with `encode`
  and `decode` methods. Two tokenizers trained on two corpora coexist; a model
  carries its tokenizer the way it carries its weights.
- `encode` applies the merges in training order (the deterministic rule every
  BPE implementation shares) and yields a `[tokens]` tensor of ids.
  `encodeFile` encodes a whole file (or glob) as one stream — the training
  pipeline encodes the corpus once, then batches. `decode` inverts exactly —
  concatenating the pieces reproduces the input byte for byte. An unseen
  character is a runtime error naming it, never a silent substitution.
- `charTokens` stays: the character floor the trained vocabularies start
  from, and the right answer when sequences are short. The trade-off is the
  user's to make — finer tokens are exact but long, learned subwords are
  shorter but frozen at training time — and the docs state it rather than
  hiding it.

## 7. Functions

```galva
fn add(a, b) {
  return a + b
}

fn scale(x, by = 2) = x * by        // single-expression function

double = x => x * 2                 // anonymous function
```

- Arguments can be passed by position, then by name: `softmax(x, over: keys)`.
- Parameters may have defaults. Named arguments may appear in any order.
- A user binding shadows a builtin of the same name — the standard library is plain
  Galva, never magic the user cannot replace.
- Rule 3: an object argument fills the parameters whose names match its fields; explicit
  arguments win over object fields.
- Functions are values. Closures capture by reference.

## 8. Control flow

```galva
if loss < 0.1 { print("done") } else if loss < 1 { print("close") } else { print("far") }

for batch in data { … }
for i in 0..10 { … }
while running { … }
repeat 3 { … }

ok = loss < 0.1 and not diverged
```

No parentheses around conditions. Braces are required. `break` and `continue` work in every
loop. Conditions must be `bool` (no truthiness).

## 9. Layers and models

A **layer** is a reusable piece of a network: it owns sub-layers and weights, and a `run`
block that computes its output.

```galva
layer Attention(dim, heads, kvHeads, headDim, window, sliding) {
  norm    = RMSNorm(dim)
  qkv     = Linear(dim, (heads + 2 * kvHeads) * headDim)
  project = Linear(heads * headDim, dim)
  rope    = Rope.yarn(theta: 150000, scale: 32)
  sinks   = weights([heads])

  run(x) {
    q, k, v = qkv(norm(x)).split(
      q: [kvHeads, group: heads / kvHeads, headDim],
      k: [kvHeads, headDim],
      v: [kvHeads, headDim],
    )
    q, k = rope(q, k)

    mask = causal()
    if sliding { mask = mask.limit(window) }

    return x + project(attention(q, k, v, mask: mask, sinks: sinks))
  }
}
```

- Members are declared with `name = …` at the top of the body. Inside `run`, members and
  parameters are used by name. There is no `this`.
- Members are written the way they are read: `mlp.up.w = mlp.up.w.descend(lr)` from outside,
  or `w = w.descend(lr)` inside `run` — one shared store, so the next call sees the update.
  This is how optimizers train a model; writing an unknown member is an error.
- `weights(shape, init: …)` declares trainable values. Default initialization is chosen per
  use and documented in `std/`.
- Calling a layer runs it: `norm(x)`.
- `repeat n as i { A(…) B(…) }` in member position builds `n` blocks, each applying its lines
  in order.
- A **model** is a layer that is also a top-level unit: it can be saved, loaded, built into a
  binary and served. `Model.load(path)` checks every stored tensor against the declared
  shapes and reports mismatches by member name.

### Precision, devices and distribution

```galva
@precision(bf16)
model GptOss(config) { … }

up = Linear(dim, hidden * 2, copies: experts, spread: gpus)
```

- `@precision(t)` sets the default dtype inside a layer or model. Numerically sensitive
  standard operations (norms, softmax) compute internally in `f32` unless told otherwise.
- `device: auto` is the default everywhere: the best available GPU, otherwise the CPU —
  and the policy is measured, not guessed: CUDA beats the CPU oracle on every benchmark
  of record, toy sizes included, so `auto` probes device 0 lazily at the first tensor
  creation and keeps it when it opens. A machine without a working GPU simply runs on
  the CPU, silently — that is the correct answer there, not a degradation. The fallback
  belongs to `auto` alone.
  Devices are explicit when it matters — a run selects its device (`galva run --device auto|cpu|cuda`),
  and a tensor lives where it was created; mixing devices in one operation is a compile-time
  or diagnostic error, never a silent transfer.
- Precedence is exact: the `--device` flag, then the `GALVA_DEVICE=auto|cpu|cuda`
  environment variable, then `auto`. Compiled binaries have no flag of their own yet;
  they select with the environment — placement is process configuration, as
  `CUDA_VISIBLE_DEVICES` already is. A device asked for by name is honored or the program
  stops: `cuda` without a working GPU is an error carrying the driver's reason, and an
  unknown value is an error listing the accepted ones. The environment is read at the
  first tensor creation, so a program without tensors never depends on it.
- A tensor that does not fit in GPU memory is a runtime error that says how large it was
  and how to run on the CPU instead. The run never moves to the CPU by itself: where a
  tensor lives is never changed behind the program's back.
- Numerics across devices are honest about floating point: within one device both engines
  are byte-exact. Across devices, summation order and the last bits of functions such as
  `sin`, `log` and `exp` legitimately differ, so one operation given identical inputs
  satisfies, for every element, `|cpu - gpu| <= 1e-6 + 1e-5 * |cpu|`. The absolute term
  matters near zero, where a purely relative bound cannot hold. The bound covers one
  operation: over a training run small differences compound, and two devices follow
  different trajectories. GPU kernels are
  deterministic: fixed reduction orders, no floating-point atomics — same seed, same data,
  same device, same bits.
- Device is an accelerator, never a semantics: a program means the same on every machine.
  Operations not yet implemented on device — convolutions today, the vision milestone's
  work — cross honestly: operands copy down, the arithmetic runs on the host bit-for-bit
  as it always has, results return to the operands' device. The crossing is counted in
  the op census, never hidden; training vision at scale pins `--device cpu` until the
  kernels land, and the documentation says so.
- `spread: gpus` shards a member across devices; the compiler inserts the communication.

## 10. Training

High level (ADR 0012):

```galva
train(model, data, epochs: 3, optimizer: AdamW(lr: 3e-4), loss: crossEntropy)
```

`train` is the manual loop, written once — never magic above it. Precisely:

- The **trainable parameters** are the tensor members of the model instance, recursively
  into member layers, in declaration order. After each step's `backward()`, the optimizer
  rebinds every member in the instance environment to a fresh detached leaf — the same
  contract as `w = w.descend(lr)` in the manual loop, because it is the same operation.
- `data` is an object with `input` and `target` tensors sharing a leading `batch` axis —
  what `batched` produces. Each step slices one batch of both and computes
  `loss(model(input_batch), target_batch)`.
- An optimizer is an object value built by a constructor — `AdamW(lr: 3e-4)` — carrying
  its own state parallel to the parameter traversal, in plain Galva in `galva.optim`.
- `loss:` is an ordinary function value of `(prediction, target)`.
- `device: auto` is the default everywhere, the measured policy of §9: the GPU when one works, the CPU otherwise — and `train` inherits the placement of the tensors it is given.

Low level:

```galva
optimizer = AdamW(model, lr: 3e-4)
for batch, step in data {
  loss = crossEntropy(model(batch.input), batch.target)
  loss.learn(optimizer)                 // gradients + optimizer step
  every 100 steps { print("step {step}  loss {loss}") }
}
```

- Differentiation is reverse-mode, performed by the compiler on the IR.
- `grad(f, wrt: params)` exposes gradients directly for custom algorithms.
- `every N steps { … }` runs its body when the enclosing loop's iteration counter
  satisfies `counter % N == 0`. Every `for`, `while` and `repeat` loop counts its
  iterations from 0 — the counter is implicit, never a variable. The body therefore
  fires on the first iteration and every N iterations after. The period is an ordinary
  expression evaluated at each check, `steps` is optional, and outside any loop the
  statement is an error. The exact desugaring is `if counter % N == 0 { body }` —
  see ADR 0006.

### The manual loop — implemented today

Under the high-level sugar, training is ordinary Galva. The pieces that exist now:

```galva
loss.backward()          // reverse-mode walk: fills .grad on every leaf involved
w.grad                   // the gradient tensor of w, same shape as w
w = w.descend(lr)        // one gradient-descent step, returned as a fresh leaf
t.detach()               // the value without the history — a fresh leaf
t.zerosLike()            // zeros with the same shape and axes
t.item()                 // a one-element tensor's number, for generation loops
```

**`adamFused(p, m, v, lrT)`** is the engine's fused form of one Adam step — the
primitive behind `galva.optim`'s `adam()`. Per element it performs exactly the
operations of the composition it replaces, in the same order, and the test
suite proves byte-identity against that composition on every device — fusion
in Galva never means approximation. Its outputs are detached leaves, exactly
the optimizer contract below. The fusion exists because the optimizer step is
twelve elementwise kernels per parameter on device; the fused form is one.
Hyperparameters are Adam's standard ones (beta1 0.9, beta2 0.999, eps 1e-8);
anyone needing others writes the composition in plain Galva, as `std/optim.gva`
documents it line by line.

**`detach` is load-bearing, not optional.** Optimizer arithmetic is tensor arithmetic,
so an update like `w - lr * m / (sqrt(v) + eps)` builds graph history. If the updated
parameter is not detached, the next step's forward pass chains into every previous
step: memory grows linearly with the number of steps and each backward walk re-walks
the whole history — training cost becomes quadratic. Every optimizer, including the
ones in `galva.optim`, detaches its outputs. This is the same contract as
`torch.no_grad` in other frameworks, except in Galva it is written in the open,
in the library, in plain code.

## 11. Units of measure

Numbers can carry physical units. Units are checked at compile time: `20ms + 5mV` is an error,
`5mV / 20ms` has unit `V/s`.

- Base units: `s`, `m`, `kg`, `A`, `K`, `V`, `Ohm`, `F`, `S`, `Hz`, `N`, `rad`, `deg`.
- SI prefixes: `n u m k M G` (`us` for microseconds).
- Tensors can carry a unit: `[6] Nm`.

### 11.1 Dimensions

A unit is a dimension — time, length, mass, current, temperature, angle — not a name
(ADR 0008). `20ms` and `0.02s` are the same type. Prefixes scale the value, never the
dimension. `kg` is a base unit in its own right. `rad` and `deg` both measure angles.
A unit string reads multiplicatively and case-sensitively: `mV` is millivolt, `Nm` is
newton·meter, `s` is the second and `S` the siemens. An unknown suffix is error E0111.

Arithmetic follows the physics:

```galva
tau = 20ms
tau + 5ms        // fine — same dimension
tau + 5mV        // error E0112 — time is not voltage
tau + 5          // error E0112 — a bare number has no dimension
tau * 2          // fine — scaling never changes a dimension
5mV / 20ms       // dimension of V/s
(3m) ** 2        // an area
tau < 1s         // fine — comparisons need the same dimension too
```

When the checker cannot know a unit, it stays silent.

### 11.2 Units at runtime

Units are erased at runtime (ADR 0021): a quantity is a plain float, normalized to
SI base units where it is evaluated. `20ms` is `0.02` seconds; `-65mV` is `-0.065` volts;
printing a quantity prints the number. Dividing by a unit quantity yields a plain ratio —
`tau / 1ms` is twenty for twenty milliseconds — which is how readable output is written.

## 12. Brain-inspired computation

```galva
neuron LIF(tau = 20ms, rest = -65mV, threshold = -50mV) {
  voltage = rest

  each step dt {
    voltage += (rest - voltage + input) / tau * dt
  }

  when voltage >= threshold {
    spike()
    voltage = rest
    pause(2ms)
  }
}

brain = network(excitatory: LIF * 800, inhibitory: LIF(tau: 10ms) * 200)
brain.connect(excitatory, inhibitory, chance: 10%, weight: 0.5mV, learning: stdp())
brain.simulate(1s, step: 0.1ms, record: [spikes])
```

- A `neuron` declares state (members), dynamics (`each step dt { … }`) and events
  (`when condition { … }`). `input` is the summed synaptic input at the current step:
  each spike that arrives contributes its synapse's weight, for that step — impulse
  semantics. Synaptic filtering (a conductance that decays over time) is the user's
  model, written in the dynamics as a state member, because the dynamics are plain
  Galva and the language does not pick your neurobiology for you.
- `Name * n` creates a population of `n` neurons.
- `network(name: population, …)` also introduces its population names as bindings in
  the calling scope — one declarative statement, exactly as `neuron LIF` introduces
  `LIF`. That is what makes `brain.connect(excitatory, inhibitory, …)` read as written:
  the names are ordinary population values, matchable, passable, never magic strings.
- `connect(source, target, chance:, weight:, delay:, seed:, learning:)` wires synapses
  into the network both populations belong to. Every pair is considered; `chance`
  (default `100%`) is the probability a synapse exists, drawn from a seeded
  deterministic generator — same seed, same network, every run. `weight` is what an
  arriving spike contributes to the target's input. `delay` is the conduction time:
  a spike emitted in a step arrives no earlier than the next one, then after the
  delay, rounded to whole steps. Connecting a population the network does not hold
  is an error in plain words.
- Populations are simulated in parallel on CPU or GPU. Spiking networks are trainable with
  surrogate gradients: `train(brain, data, surrogate: fastSigmoid)`.

### 12.4 Plasticity — STDP

`learning: stdp()` on a connection makes its synapses plastic. The rule is the classical
pair-based spike-timing-dependent plasticity of Bi & Poo (1998), in the nearest-spike
form the literature simulates (Song, Miller & Abbott 2000): every synapse remembers when
its source and target neurons last spiked, and every spike updates the weight by an
amount that decays exponentially with the timing difference.

- When the target spikes at time `t` and the source last spiked at `t_pre < t`, the
  pairing is causal — the source contributed — and the synapse potentiates:
  `Δw = a_plus · w₀ · exp(-(t - t_pre) / tau_plus)`.
- When the source spikes at time `t` and the target last spiked at `t_post < t`, the
  pairing is anti-causal and the synapse depresses:
  `Δw = -a_minus · w₀ · exp(-(t - t_post) / tau_minus)`.
- `w₀` is the synapse's initial weight. Amplitudes are dimensionless fractions of it —
  the rule is exact in whatever quantity the user's weights mean, because plasticity
  scales with the synapse, not with a unit the language chooses. Weights are hard-bounded
  in `[0, max · w₀]` — a synapse never inverts its sign, and potentiation saturates
  instead of exploding.
- `stdp(tau_plus: 20ms, tau_minus: 20ms, a_plus: 1%, a_minus: 1.05%, max: 200%)` — the
  defaults are the literature's: 20ms windows, and depression slightly stronger than
  potentiation, the ratio Song & Abbott showed is required for stable learning. With
  the defaults, a perfectly coincident causal pairing strengthens the synapse by one
  percent of its initial weight per pair.
- Updates apply at spike time, inside the step the spike is emitted, before delivery —
  a potentiated synapse carries its new weight from the next spike on. Plasticity is
  deterministic: same seed, same times, same weights.

### 12.1 Simulation semantics

Simulation is clock-driven at the fixed `step:` duration (ADR 0022). Within one step,
in order: synaptic input is summed, every `each step dt` block runs with `dt` bound to
the step duration, every `when` condition is evaluated and its block run, then recorders
sample. A spike emitted in a step never affects that same step — it arrives at its targets
no earlier than the next one. `pause(d)` suspends the neuron's dynamics for the duration
`d`: input arriving during the refractory period is lost, not accumulated. Events are a
property of the model, not of the hardware — the semantics are identical whether the
execution is dense and clock-driven (CPU, GPU) or event-driven (neuromorphic targets).

### 12.2 Geometry

Neurons can be positioned in space. Positioning is part of the population expression:

```galva
brain = network(
  excitatory: LIF * 800 at grid(20, 40, spacing: 100um),
  inhibitory: LIF(tau: 10ms) * 200 at grid(10, 20, spacing: 100um),
)
```

- `grid(rows, cols, spacing:)` lays the population on a rectangular grid; positions are
  distances, so `dist` below carries the length dimension. Without `at`, a population is
  unpositioned.
- Inside `connect`, the expressions for `chance:`, `weight:` and `delay:` may use `dist` —
  the distance between the source and target neuron of each candidate synapse — and
  `rand`, a uniform draw in [0,1) per candidate pair, deterministic under `seed:`. `rand`
  is the honest way to break symmetry: identical initial weights cancel the upstream
  gradient exactly, and gradient training needs heterogeneity to learn at all.

```galva
brain.connect(excitatory, inhibitory,
  chance: 60% * exp(-(dist / 200um) ** 2),
  delay: dist / (1m / 1s),
  weight: 0.5mV)
```

  Nearby neurons connect densely, distant ones sparsely, and conduction delay follows
  the axon length — the topology of a cortical column in three lines. Positions are
  runtime values, so the static checker cannot know whether a population is positioned;
  using `dist` when either population is unpositioned is a runtime error that names the
  missing `at` — the same honesty the interpreter keeps everywhere else. `dist` exists
  only inside `connect`'s pair expressions; anywhere else it is an unknown name (E0101).

  One quantization truth, because clock-driven simulation makes it unavoidable: a delay
  smaller than one step cannot be told apart from zero — both arrive at the first step
  after the spike. Choose `step:` so that the conduction delays the model cares about
  span several steps.

### 12.3 Input and recording

A network with no drive does nothing — neurons sit at rest and no spike ever leaves.
External input enters through `simulate`'s `input:` argument, a record mapping population
names to drives. A drive is either a number — the constant injected into every neuron of
that population at every step — or a tensor carrying a `time` axis, injected step by step:
**the `time` axis counts simulation steps**, so one element is consumed per step and the
axis must be at least as long as the run (extra frames past the duration are unused; a
shorter `time` axis is a runtime error naming the shortage). The non-`time` axes map onto
the population's neurons in row-major order: their sizes must multiply to the population
size, or to 1 to broadcast one channel to every neuron — anything else is an error in
plain words. The drive adds into the dynamics' `input` binding, in whatever quantity the
neuron's equation expects — the language carries the number, the units are the user's model.

```galva
rec = brain.simulate(1s, step: 0.1ms, input: {excitatory: 20mV}, record: [spikes])

// A time-varying drive — audio: the simulation step is chosen to match the data.
snd = audio("voice.wav")                  // [time, channels] at 8kHz — one step per sample
rec = brain.simulate(1024ms, step: 0.125ms,
  input: {ears: snd}, record: [spikes])
```

Encoding stays userland by design: rate coding, latency coding and delta coding are
what you write, not what the runtime assumes — a spectrogram scaled by a gain is rate
coding, and the language never picks your neuroscience for you. `train`'s per-example
`input:` accepts the same constant-or-temporal drives — see §12.5.

`simulate` runs the clock and returns the recordings asked for. `record:` is a list of
recorders; the `spikes` recorder — a builtin value of the language, since a recorder is
part of the simulation runtime, not library logic — asks for every spike as
`{time, population, index}` (the time in seconds, the population name, the neuron's index
in its population), gathered into `rec.spikes` in firing order. Recording state members
over time is specified with the rest of the recording surface when populations and
connections land — the spiking example uses only `spikes`.

### 12.5 Supervised training — surrogate-gradient BPTT

```galva
train(brain, examples, output: "readout", readout: max, surrogate: fastSigmoid,
      step: 0.1ms, lr: 1e-3, epochs: 10)
```

A spiking network learns by backpropagation through time, the standard of the literature
(Zenke & Vogels 2021). The spike is a Heaviside step — derivative zero almost everywhere —
so the backward pass replaces it with a smooth surrogate derivative while the forward pass
simulates true spikes. What makes Galva's version structural rather than hard-coded: the
dynamics the gradients flow through are *the user's own `each step` and `when` blocks*,
differentiated at setup by evaluating them in dual numbers — every state member seeded in
turn yields the exact per-step Jacobian of whatever equation was written. Any neuron a
user can declare is trainable; the framework imposes no model.

- `examples` is a list of `{input: {pop: drive}, class: k}` — the same `input` shape
  `simulate` takes, per example: a constant drive per population, or a tensor carrying
  a `time` axis consumed one frame per step (the same axes, sizes and errors as §12.3) —
  plus the index of the output neuron that should win. The drive is data, not a
  parameter: no gradient flows through it; each frame enters the step's trace as a
  constant. Encoding richer than the drive itself is the user's model, expressed in
  the dynamics, never a builtin.
- `output:` names the readout population. Its neurons are non-spiking integrators in
  the literature's sense — a `neuron` with no `when` block never spikes, its voltage
  simply accumulates; that is the expressible thing already.
- `readout:` picks how a logit is read from an output neuron's voltage trace:
  `max` — max-over-time (Zenke & Vogels's Tempotron-inspired choice), `sum` — the
  integral over the window. The readout variable is the neuron's first declared
  state member. The loss is cross-entropy over the output neurons' logits.
- `target_rate:` and `rate_penalty:` — firing-rate regularisation, the
  literature's answer to the dead-neuron problem (Zenke & Vogels 2021;
  Nowotny's EventProp work). Networks fail below a few spikes per trial and
  above a hundred, so every spiking population that receives synapses and
  is not the output is pulled toward `target_rate` spikes per example with
  strength `rate_penalty`: `L_reg = ½k·(n_l - ν)²` per neuron, injected into
  the backward sweep at every step's surrogate — the surrogate makes the
  spike count differentiable. Both optional; off by default.
- `surrogate:` names the smooth stand-in for the spike derivative. `fastSigmoid`
  (default) is the literature's winner: `σ'(x) = γ / (1 + β·|x|)²` with
  `x = voltage - threshold`, `β = 10`, `γ = 1`; also `arctan` (`γ·β / (1 + (π·β·x/2)²)`)
  and `triangular` (`γ·max(0, 1 - β·|x|)`), each callable with `beta:`/`gamma:` to
  override. Every weight in every connection trains; the update is plain SGD,
  `w -= lr · ∂L/∂w`, applied per example per epoch — no momentum, no schedule, honest.
- Updates apply after each example's backward pass and persist in the network — like
  STDP, trained weights are the network's state afterward. Determinism holds: no draws
  anywhere in the backward pass.
- The honest cost, disclosed because the documents rule demands it: BPTT stores every
  step's state and Jacobian — O(steps × neurons × states²) — the interpreter is the
  correctness oracle, and the compiled backend inherits the same semantics measured
  against it. e-prop and EventProp-style exact adjoints are later backends; the
  user-visible semantics do not change with them.

## 13. Agents and real time

```galva
agent Arm {
  sense joints: [6] rad, camera: [480, 640, 3]
  act   torque: [6] Nm, between: -5Nm..5Nm
  brain = Transformer(dim: 256, layers: 4)

  every 10ms { act(brain(sense)) }
}
```

`sense` declares inputs, `act` declares outputs with enforced limits, `every` declares a
periodic loop. Agents can run in a simulator or against real devices through drivers.

## 14. Kernels

```galva
kernel fastNorm(x: [tokens, dim], scale: [dim]) -> [tokens, dim] {
  parallel t in tokens {
    total = sum(d in dim) { x[t, d] ** 2 }
    for d in dim { out[t, d] = x[t, d] / sqrt(total / dim + 1e-5) * scale[d] }
  }
}
```

- `parallel i in axis` iterations run concurrently; the compiler maps them to GPU threads or
  CPU vector lanes. Writes from different iterations to the same element are a compile error.
- `out` is the result tensor, with the declared return shape.
- Kernels are differentiable when every operation inside them is.

## 15. Modules

```galva
use galva.nn                 // standard library module
use "./blocks.gva"           // local file
export layer Block(…) { … }  // visible to importers
```

Everything is private to its file unless marked `export`.

Resolution: `use "./file.gva"` resolves relative to the importing file. `use galva.nn`
resolves to `std/nn.gva` (or `std/nn/mod.gva`) inside the standard library directory,
which is located once per program, in this order (ADR 0019):

1. `GALVA_STD`, when it names a real directory — explicit intent wins.
2. Walking up directories from the importing file — a project's own `std/` always
   wins over the installation's, so a checkout can develop the library against its
   own programs.
3. `<executable>/../share/galva/std` — the installed layout.
4. Walking up from the executable's own directory — development builds and
   side-by-side layouts where the library sits next to the binary.

One program has one standard library: the first directory the search finds, never a
mix of modules from several places. A module is evaluated once, in its own global
scope — builtins are visible, the importer's names are not — and only its `export`ed
declarations become visible to the importer. Circular imports are an error in plain
words.

Module paths begin with the standard library's name: the first component must be
`galva` itself — `use delta.nn` is an error in plain words, never a silent alias for
`use galva.nn`. (Anything else would make a typo indistinguishable from intent.)

`use galva` bare is the prelude: it loads every top-level module of `std/`, in sorted
order — exactly as if each `use galva.<name>` line were written out (ADR 0014). A new
standard module joins the prelude automatically, and writing `use galva` together with
`use galva.nn` is harmless because every module evaluates once. A module path that
resolves to nothing is a compile-time error naming what was written and where the
search walked — in the checker as in both engines, never silence.

## 16. Diagnostics

Every compile error follows this shape:

```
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

Line one says what is wrong in plain English. Then: the code, the conflicting facts, where
they came from (`why`), and a likely `fix`. Each code has a documentation page.

## 17. Tooling

| Command | Result |
|---|---|
| `galva new <name>` | create a project |
| `galva run file.gva` | compile just in time and run |
| `galva check file.gva` | type, shape and unit checking only |
| `galva build file.gva` | native executable (CPU code + embedded GPU kernels + memory plan) |
| `galva build --lib` | shared library with a C ABI |
| `galva build --target wasm-webgpu` | browser build |
| `galva explain file.gva` | the anatomy of a model: layer tree, member shapes, parameter counts |
| `galva debug file.gva` | re-run with full instrumentation — the replay runner |
| `galva test`, `galva fmt` | tests and formatter |

A built model executable exposes `generate`, `serve`, `train` and `inspect` subcommands.

### Learning debugger levels

| Level | Behaviour | Cost goal |
|---|---|---|
| `off` | debug code not generated — `--debug off` or `GALVA_DEBUG=off` | none |
| `watch` (default for training) | NaN/Inf detection and statistics fused into production, gradient norms per step | a few percent, to be measured |
| `replay` | when a watch fires, re-execute deterministically and replay that step fully instrumented | paid only on failure |

The debugger is a terminal instrument — values, sentences and source frames, never a
service to run. Its semantics (ADR 0018):

- **watch is the default for training.** Every tensor the engine produces is scanned for
  NaN and ±Inf. The first non-finite value stops the run with a report that names the
  step (counted by `backward()` calls), forward or backward, the operation, the layer
  being run, and the source line — rendered with the code frame, like every diagnostic.
  One root cause in plain words, never a cascade of downstream NaNs. On GPU the scan
  runs on the device, fused into the generated kernels, and detection lands at the
  step boundary — identical in identity, deferred in time by at most a step.
- **Gradient health** is watched per step: after each backward, per-leaf gradient norms.
  A norm that spikes — beyond both an absolute floor and a large multiple of its own
  running median — is reported with its numbers. A healthy large norm is not a fault;
  a spike is.
- **Dead units and router collapse** are statistical sentinels read once per step over
  only the tensors they are about: a `relu` output that is exactly all-zero for many
  consecutive steps cannot fire again; a routing softmax whose weights saturate near
  one-hot for many consecutive steps has collapsed. Each threshold is documented next
  to its sentinel and printed when it fires.
- **replay is re-execution, not capture.** Execution is deterministic — same seed, same
  data, same device, same bits — so `galva debug` simply runs the program again with
  full instrumentation: the fault fires again at the same step, and the instrumented
  pass dumps the producing operation and its inputs' statistics. Snapshots (restarting
  mid-run instead of from zero) are a cost optimization of identical semantics —
  future work, documented as such.
- `galva explain` interprets the program in explain mode: construction of layers and
  models is recorded, `train` is a no-op, and the anatomy prints at the end — the layer
  tree, member shapes, per-member and total parameter counts. The program's own `print`
  output is silenced there: execution is partial by design, so anything printed would
  describe a run that did not happen.

## 18. Open questions

Tracked here until decided by an ADR:

1. ~~Exact dynamic-axis naming for all data sources.~~ Decided for data loading in ADR 0011.
2. Generics syntax for user-defined layers polymorphic over dtype.
3. Error handling for I/O — decided for data loading in ADR 0011 (runtime errors in plain words); still open beyond it.
4. Package manager and registry design.
