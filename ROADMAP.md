# Galva Roadmap

Status legend: `planned` · `in progress` · `done`. A milestone is `done` only when its exit
criteria pass in the local verification suite. Website and documentation work runs alongside every milestone.

| # | Milestone | Status |
|---|---|---|
| M0 | Foundations: spec, repository, verification, website skeleton | done |
| M1 | Syntax: lexer, parser, diagnostics, `galva check` (parse only), formatter | done |
| M2 | Checking: names, types, named axes, units | done |
| M3 | Reference interpreter: tensors, autodiff, CPU | done |
| M4 | Standard library for networks and training | done |
| M5 | Native CPU compiler (LLVM), `galva build` | done — M4 programs run natively byte-exact, benchmarks in `benches/`; composite printing byte-exact, `len` on objects and text, native errors carry source locations, convolutions compile and differentiate natively, the trainable tokenizer and `text()` compile byte-exact, the `train` construct compiles — train-xor trains natively byte-identical through nested library layers, `concat`/`rope` and the int/float conversions compile byte-exact, deep native errors carry source locations; the fusion campaign is measured to completion (ADR 0016): the compiler-level tensor IR is sequenced to M6, where fusion into GPU kernels is the dominant lever |
| M6 | CUDA backend | done — tiny-gpt trains on the GTX 1650, per-op parity proven within documented tolerances, within-device determinism byte-exact, CUDA 2x faster than CPU on the standing workload (3x at dim-128 scale and widening); the fused Adam primitive measured -21% wall on device; CUDA Graphs and IR-fusion sequenced openly to M11 |
| M7 | Learning debugger: `explain`, `watch`, NaN trace, `replay` | done — injected faults each detected with layer, step and source line; watch on by default, CUDA overhead +9.5% measured (CPU +22%, consolidation published in ADR 0018) |
| M8 | Editor tooling for Galva Studio: language server, structured debugger output | resequenced — happens with Studio construction (ADR 0020) |
| M9 | Brain-inspired computation: neurons, networks, units in simulation | done in the interpreter — neurons, populations, networks, `connect`, geometric `dist`-connectivity, STDP and `simulate` run; `std/brain.gva` carries canonical neurons in plain Galva; `examples/neurons.gva` runs the microcircuit; surrogate-gradient BPTT trains any declared neuron through its own differentiated dynamics (gradient verified against finite differences, XOR learned end-to-end); the compiled backend still refuses spiking programs honestly |
| M10 | Modalities and deployment: vision, audio, RL/agents, WASM/WebGPU, `serve` | in progress — `audio()` decodes WAV into `[time, channels]`, `spectrogram` slides a Hann window into `freq` (shared radix-2 FFT, byte-exact native parity), and `simulate` and `train` accept time-varying tensor drives — every modality can drive spikes *and learn from them*; vision/video, RL, WASM/WebGPU and `serve` remain open |
| M11 | Large models: GPT-OSS loads and generates, multi-GPU `spread` | planned |

## M0 — Foundations ✅

- `AGENTS.md`, `SPEC.md` v0.1, `ROADMAP.md`, `README.md`, licenses, `CHANGELOG.md`.
- Rust workspace with pinned toolchain, `cargo deny` configuration. Verification is
  local and total: fmt, clippy strict, the full workspace test suite — oracle-parity
  and compiled examples included — `cargo deny`, the docs-sample harness and the
  website build, run before every push. GitHub Actions CI was restored on
  2026-12-15 and retired the next day by Moussa's decision — the account could not
  run it and the local gate covers the same ground; verification automation lives
  in the workspace tests, not in a remote service.
- Astro + Starlight website with EN/FR i18n, design tokens, landing page, docs skeleton,
  roadmap page fed by `website/public/status.json`.

**Exit:** verification automated and green; website builds in both languages with
Lighthouse ≥ 95. (Written originally as "CI green"; CI was never runnable on the
account and was retired unused — the criterion's intent, automated verification
that cannot be skipped silently, is met by the workspace test gate: parity,
examples, fuzzers, wrong-program catalogue and docs samples are all pinned there.)

## M1 — Syntax ✅

- Lexer with spans, unit literals, interpolated text, newline rules (SPEC §3).
- Parser for the whole SPEC grammar into a typed AST; error recovery (several errors per run).
- Diagnostics crate and rendering style (SPEC §16).
- `galva check` reports syntax errors; `galva fmt` formats.
- Parser fuzzing.

**Exit:** every code block in `SPEC.md` and `examples/` parses; snapshot tests for AST and
syntax errors; fuzzer runs without panic.

## M2 — Checking ✅

- Name resolution, modules, `export`.
- Type inference, optional types, `none` safety.
- Named-axis shape checking (SPEC §6), units (SPEC §11).

Progress so far:

- `galva-types` exists: name resolution with suggestions, type inference with
  constant folding, and named-axis shape checking — broadcast mismatches,
  contraction validity, duplicate-axis rejection, all before running.
- The checker's law is *never a false positive*: unknown shapes stay silent.
  Every runnable example checks clean in the workspace tests; wrong programs produce `E0101`/`E02xx`
  diagnostics with fixes.
- Inference flows through user function bodies with the arguments' real types:
  a shape mistake deep inside `forward` is caught at the call that causes it.
- Modules work end to end: `use`/`export`, privacy, cycle detection,
  checked statically and pinned in the workspace tests.
- `none` safety — **done** (ADR 0007, SPEC §4.1): optional types inferred
  from the flow, narrowing through `!= none`, `== none`, `not`, `and`, `or`,
  early `return`/`break`/`continue` and `??`, error E0110 with the origin of
  the `none`. The checker's assignment rule now follows SPEC §4 (reassign the
  nearest binding). The interpreter's refusal of `tensor != none` was fixed in
  the same change. Limit: optional types do not cross function calls until
  annotations are checked.
- Units of measure — **done** (ADR 0008, SPEC §11.1): dimension algebra in the
  checker, `20ms + 5mV` caught as E0112 before running, unknown suffixes as
  E0111, composition through `*` `/` `**` (a dimensionless result is a plain
  number), units flowing through calls with the arguments' real types.
  Checking only at that milestone — quantities evaluate at runtime since the
  first slice of M9 (ADR 0021). A real hole found and fixed in the doing:
  single-expression function bodies were never checked at all.
- Checked annotations — **done** (ADR 0009, SPEC §5.1): parameter, return and
  const annotations are verified contracts (E0113/E0114), annotated bodies
  check before anyone calls, and `none` safety plus units finally cross
  declared boundaries. dtype checking waits on dtype tracking itself; object
  types in type position are future work. A hole found in the doing: `const`
  was never checked at all.
- M2's checking surface is complete for what the language writes today:
  names, types, shapes, `none` safety, units, annotations. Remaining before
  the milestone closes: broadening the wrong-program catalogue and deciding
  the gpt-oss exit criterion, which depends on the M8/M11 library existing.
- Exit criterion — **decided (Moussa)**: redefined. The GPT-OSS check moves to
  M11, where the library the example needs (`GptOss`, `load`, `generate`)
  lives. M2 closes on the work that is real today: every program writable in
  the current language checks clean, and the catalogue of wrong programs
  produces the expected diagnostics, each documented in EN and FR.
- **Done.** Every runnable example — language examples, `std/`, and all ten
  Academy programs — checks clean and is pinned in the workspace tests. The catalogue in
  `tests/wrong/` pins twenty wrong programs end to end through the real CLI,
  every diagnostic code a user can meet (E0001–E0012 lexer/parser,
  E0101–E0114 checker, E0201–E0203 shapes, E0300 runtime), each with its own
  documented section in the error-messages pages, EN and FR. Closing the
  catalogue surfaced and fixed a real violation of the checker's law:
  `tensor(...)` literals were typed as zero-axis tensors, a false positive on
  correct programs — the checker now tracks their declared axes. SPEC §16's
  example was aligned with the diagnostic the compiler actually prints.

Sequencing note: M2 is built after M3/M4 even though it is numbered earlier — the
interpreter had to exist first as the correctness oracle, and the checker needs real
programs to check. But M5 is impossible without M2: native code generation needs
statically known types and shapes, so the checker lands before the compiler.

**Exit:** every program writable in the current language checks clean, and a
catalogue of wrong programs produces the expected diagnostics, each documented
in EN and FR. (The GPT-OSS check is an M11 exit item — its library lives there.)

## M3 — Reference interpreter ✅

- Tensor IR, CPU interpreter, reverse-mode autodiff with finite-difference gradient checks.

**Exit:** an MLP learns MNIST to a documented accuracy, reproducibly, from a `.gva` file.

## M4 — Standard library ✅

- `Linear`, `Embedding`, norms, attention, RoPE, convolutions, optimizers, losses, data
  sources for text and images, tokenizers, `train`.

Progress so far:

- The tensor engine grew the transformer primitives: `gather` (embedding lookup),
  `split`, multi-axis contraction, `causalMask`, `argmax`, `rename`/`flat`, `detach`,
  all with finite-difference-verified gradients — including a composite gradcheck of
  the full attention path, which caught real gradient corruption through `rename`.
- `examples/tiny-gpt.gva` — a two-layer multi-head GPT written in plain Galva, with
  an Adam optimizer written in Galva itself — trains on tinyshakespeare:
  loss 2.63 → 2.05 over 2000 steps in the reference interpreter
  (`cargo run --release -p galva-cli -- run examples/tiny-gpt.gva`). Generation is
  still repetitive: the interpreter's speed caps how much the model can train, and
  greedy decoding amplifies it. The mechanism is proven; quality scales with M5's
  native compiler.
- The library itself has begun: `std/nn.gva` (`linear`, initializers, `rmsNorm`,
  `causalAttention`, `feedForward`) and `std/optim.gva` (Adam written in plain Galva).
  `examples/mlp-std.gva` trains XOR through them and `examples/tiny-gpt.gva` is
  rewritten on the library — the attention mechanism lives in `std/nn.gva` where
  anyone can read it. Building it exposed and fixed deep semantic bugs: axis names
  in `over:` were evaluated as variables in method calls (SPEC §6.1 says they are
  axis positions, always), optimizer updates that forget `detach` chain the autodiff
  graph through every step — quadratic cost — and module isolation means library
  functions receive axis sizes as explicit parameters. `detach` is now specified
  in SPEC §10 and the library detaches for you.
- `mseLoss` joins the losses, and reductions remove several axes as the spec
  always said — `examples/learn-linear.gva` recovers y = 2x + 1 exactly through
  the library.
- Convolutions landed (ADR 0010, SPEC §6.4): `conv1d`/`conv2d` slide kernel
  windows along the input's spatial axes by name, `padding: same` pads
  asymmetrically when needed, forward and backward gradcheck-verified, and
  `examples/learn-conv.gva` learns through a convolution end to end.
- Data sources landed (ADR 0011, SPEC §6.5): `text()` with deterministic globs,
  `images()` for PGM/PPM, `batched`/`shuffled` — the dynamic axes of SPEC §6.1
  meeting real data for the first time, errors naming the path, never silent.
- `train` executes (ADR 0012, SPEC §10): trainable parameters are the tensor
  members of the model instance recursively, `AdamW` is an object written in
  plain Galva, and `examples/train-xor.gva` learns XOR through nested member
  layers — no new mutation semantics entered the language.
- RoPE landed in `galva.nn` — rotary position embedding in plain Galva
  (`iota`, broadcasting, `sin`/`cos`, `narrow`, `concat`), verified against
  hand-computed rotation angles; the primitives it needed (`concat`, `sin`/`cos`,
  scalar-base exponentiation) are gradcheck-verified.
- `Linear` and `Embedding` layers joined the library: train discovers
  parameters by traversing layer members, so weights must live in layers —
  composition is one honest `rename` at the boundary, the same line attention
  writes internally.
- The tokenizer is trainable (ADR 0013, SPEC §6.6): byte-pair encoding trained
  on the user's own corpus — incremental training and encoding, 1.1MB corpus
  end to end in seconds, decode byte-exact. `examples-planned/hello-gpt.gva` now shows it.

**Closure.** Every word of the scope line exists, tested and documented:
`Linear`, `Embedding`, norms, attention, RoPE, convolutions, optimizers,
losses, data sources for text and images, tokenizers, `train`. One honest
limitation, sequenced rather than hidden: the pieces added in this milestone
run in the **reference interpreter**; their native compilation is M5's work
(the compiled-subset boundary is explicit in the compiler, and the byte-exact
example suite guards what does compile).

**Exit:** a small GPT trains on a small text corpus and generates text, all in Galva.

## M5 — Native CPU compiler ✅

- LLVM code generation, operation fusion, memory planning, `galva build` executables.

Architecture and first facts in ADR 0002. The opening measurement (tiny-gpt,
instrumented interpreter) found the honest targets: backward is 75% of runtime,
forward kernels 18%, interpreter dispatch only 8% — so the compiler's value is
fusion and memory planning, not removing interpretation. Work proceeds in slices,
each validated by parity against the interpreter:

1. Profiling infrastructure — **done** (`GALVA_PROFILE=1`).
2. `galva-tensor` kernel costs — **done: 16.4× on the standing workload**
   (`benches/README.md`); the in-place-accumulation experiment measured slower
   and was reverted unmerged, a documented negative result.
3. `galva build` end-to-end pipeline on the static scalar subset — **done**:
   integers, floats, strict booleans, arithmetic, lazy logic, `if`/`for`,
   recursive integer functions, `print` — compiled through LLVM 18 (inkwell,
   system library) to native executables, 14 parity tests, invalid IR rejected
   by LLVM's verifier at compile time. fib(35): ~18.0 s interpreted, ~0.05 s
   native, byte-identical output (`benches/README.md`).
4. Tensor values in compiled programs — **done**: constructors, arithmetic,
   scalar mixing, print parity, correct ownership (no leaks in loops), the
   runtime statically linked into every executable. 22/22 parity tests.
5. Autodiff compiles — **done**: backward/grad/detach in compiled programs,
   a compiled regression converges byte-identically; lexical scoping matches
   the interpreter; 27/27 parity tests. Honest measurement: kernel-dominated
   training runs at rough par compiled-vs-interpreted — as ADR 0002 predicts,
   since both sides share the kernels.
6. The tensor math vocabulary compiles — **done**: unary math, softmax,
   argmax, gather, crossEntropy, iota, causalMask, narrow, `**`, and the
   method forms `x.dot`/`x.rename`/`x.split`/`x.narrow` — the surface
   `std/nn.gva` is written in. 30/30 parity tests byte-exact.
7. The full tiny-gpt surface compiles — **done**: typed user functions with
   monomorphized tensor/list/object signatures, module-level globals with the
   interpreter's write-through semantics, modules (`use galva.nn`) with real
   isolation, strings with interpolation, lists (push/iterate/destructure),
   objects with compile-time member shapes, the corpus builtins. tiny-gpt
   trains natively byte-identical to the interpreter — the M5 exit criterion —
   45/45 parity tests.
8. The fusion campaign — **done, measured to completion** (ADR 0016). First
   round: 2.1× on both sides — the op census (`GALVA_TENSOR_CENSUS=1`) showed
   contraction at 46.5% of wall time, not the elementwise chains ADR 0002
   expected; the vectorized matmul inner loop carried the win, bit-exact.
   Second round: the census gained forward/backward splitting and decided the
   campaign — backward's graph machinery costs nothing measurable (38% is
   almost entirely leaf kernels), so compiler-level IR fusion of the backward
   pass has no CPU upside left; row-parallel contraction shipped behind a
   measured 2²²-MAC cutoff (1.8–2.1× above the wash point, bit-exact by
   construction and test-pinned — capability for large models, neutral on
   tiny-gpt by design). Three negative results documented rather than hidden:
   in-place accumulation, per-row parallel tasks, and the strided-copy
   elimination that measured 20% slower — the canonicalization copy is the
   optimization, not the overhead. The compiler-level tensor IR is sequenced
   to M6, where fusion into GPU kernels is the dominant lever and the same
   IR serves optimizer and CUDA backend — measurement, not preference.
9. Layers compile — **done** (ADR 0004): instantiation with constructor
   specialization, `run` dispatch through the hidden instance word, member
   reads and persistent writes, nested composition, external member
   assignment (`mlp.up.w = …` — the optimizer pattern, byte-exact training
   through layers, memory-flat over 3000 steps), repeat chains
   (`repeat n as i { A(…) B(…) }` in member position, heterogeneous lines,
   runtime repetition count, pipe composition). Ownership exact: layer
   instances drop at scope end through object machinery — a real leak and a
   real double-free were found and fixed in the doing.
10. Closures compile — **done** (ADR 0005): capture **by reference** exactly
    as the spec says, never a snapshot. Capture analysis is compile-time
    and syntactic; captures move into one shared reference-counted store at
    creation, and every read and write afterwards compiles through it. The
    classic tests pass byte-exact: reassignment after creation visible
    inside (11 then 21), closures passed as arguments, fresh loop captures,
    and a closure escaping its dead frame (counter → 101, 102).
11. Data builtins compile — **done**: `idxImages`/`idxLabels`/`accuracy`
    mirror the oracle down to the magic bytes. `examples/learn-mnist.gva`
    — a real two-layer network trained end to end on 60000 handwritten
    digits — compiles to a native binary and trains byte-exact (same loss
    at every logged step, same accuracy digit for digit). Method-form
    reductions `x.sum`/`x.mean` compile. A real correctness bug was found
    by probing: compound assignment (`+= -= *= /=`) compiled as plain
    assignment, silently discarding the operator — fixed by desugaring
    exactly like the oracle, with regression tests.
12. `every N steps` compiles — **done** (ADR 0006): the exact desugaring
    `if counter % N == 0 { body }` in both engines, an implicit counter per
    loop starting at 0 so the first iteration fires, nearest-enclosing-loop
    scoping, compile-time error outside loops in the compiled backend.
    Objects as layer members compile — **done**: config objects construct,
    read inside `run` and read externally (`b.cfg.width`) byte-exact; the
    object shape is compile-time information ScalarTy cannot carry, so the
    constructor registers it and member reads recover it — never guessed;
    memory flat over 20,000 constructions. Nested objects compile too —
    `{ inner: { width: 4 } }` at any depth, shapes recovered through
    compile-time tables keyed by parent shape, collisions rejected in
    words, a latent tag-4 leak in object literals found and fixed in the
    doing. Next measured gaps, in order: `when` (M7 event sugar); the
    high-level `use galva` API (M8). Lists of objects and lists of layer
   instances compile too, and `none` is a valid object member — optional
   config compiles byte-exact, reads compile-time definite. Lists:
   construction, indexing, push, iteration byte-exact, shape-guided typing
   like chains, memory flat over 20,000 iterations; layer iteration drops
   through object machinery — a real leak in the iteration drop-previous
   found and fixed. Done since the audit:
   object literals,
   nested lists depth-two (self-describing runtime lists — the element tag
   is adopted at first push, drops recurse; memory-flat under stress),
   printing whole lists byte-exact, tensor comparisons in both engines
   (mask tensors, 1.0/0.0, no gradient — SPEC §6.2 carries the convention),
   the `weights` constructor bit-exact (plus a real divergence fixed:
   compiled `randn` defaulted to seed 0, the oracle uses 42),
   break/continue, repeat, const, none/`??`,
   single-expression functions, lists of strings with iteration, indexing,
   destructuring and concatenation (the runtime element flag became a type
   tag — backwards compatible, memory-flat under stress). Details: const
   (ownership-correct through loop exits,
   memory-stable under 100k-iteration tensor stress), `none` with holey
   variables and `??` (the learn-xor pattern compiles byte-exact — with one
   documented divergence: the interpreter rejected `tensor != none` at runtime
   while the spec mandates absence checks; resolved by the M2 none-safety
   slice, both engines now agree). Completing the
   language comes before further optimization (directive of 2026-12-08); each
   feature lands interpreter-oracle first, then compiled, with parity tests.
13. The M4 training pieces compile — **done**: `conv1d`/`conv2d` (forward,
    stride, the three padding modes, gradients through the kernel — an
    80-step convolution-learning loop byte-exact), the trainable tokenizer
    (`trainTokenizer`, `encode`/`encodeFile`/`decode`, globs and directory
    expansion mirroring the oracle, `text()` besides), and the `train`
    construct itself (ADR 0012 compiled): trainable parameters are
    compile-time member paths into the instance — collection and rebinding
    share one vector, so order is consistent by construction — the batch
    loop is dynamic, and every step inside it is the very machinery user
    code compiles to: forward through the layer, the loss closure invoked
    with move semantics, backward, the optimizer's own `step` member
    closure, parameters rebound in place through the shared stores.
    `examples/train-xor.gva` — 400 epochs through nested library layers —
    trains byte-identical to the interpreter. Found in the doing: capture
    redirections leaked across function compilations (a structural bug any
    closure-in-a-function program would have hit), shapes froze at capture
    time instead of tracking member extensions, and the scope epilogue
    dropped tokenizers through the list dropper — an infinite loop after a
    correct output. Loss as a lambda only for now; `loss: crossEntropy`
    passed bare is honestly rejected. `concat` compiles byte-exact (any
    axis, leading or not), `rope` with it — plain Galva all the way down,
    so every piece it touches came along: `sin`/`cos` tensor unary,
    scalar ** tensor through `pow_base` (the evaluator's second power
    rule), and the `int`/`float` conversions with the oracle's exact
    semantics (truncation toward zero, booleans as 0/1, trimmed text
    parse). Attention composed with rope — the transformer pattern —
    compiles byte-exact.

**Exit:** M4 programs run natively with results matching the interpreter; benchmarks
published in `benches/` with hardware and commands.

## M6 — CUDA backend ✅

- Device management, cuBLAS/cuDNN dispatch, generated PTX for fused ops, parity tests.

Architecture in ADR 0017. The measured facts that shape it: device residency is
the only design that can win (per-op transfers never amortize), tiny-gpt may
never be faster on this GPU and the exit is correctness — capability proven,
speed published honestly whatever it says. cuDNN is present and loadable but
deliberately unused until a measurement justifies it (the transformer has no
convolutions). Work proceeds in slices, parity green at every step:

1. `galva-cuda` infrastructure — **done**: dynamic driver/cuBLAS loading (leaked
   process-wide by design, never unloaded under live function pointers), primary
   context ownership with exact-release Drop, device memory with exact-size copy
   discipline, PTX modules JIT-compiled by the driver at load, kernels launched
   1-D with by-value marshalling. The proof kernel fills 1000 floats on the
   GTX 1650 byte-exact; invalid PTX is rejected with the driver's own words;
   6/6 tests, GPU-skip clean, zero `unsafe` outside the FFI module.
2. The storage refactor — **done**: `Tensor.storage` is the `Cpu`/`Cuda` enum
   of ADR 0017, ~100 access sites migrated compiler-driven, the one transfer
   point (`host_copy`) in place and unit-tested on real hardware — CUDA-resident
   numbers round-trip bit-exact, and the CPU accessor refuses device residency
   with a message naming the engine bug. Acceptance exactly as written: 97/97
   parity byte-identical, zero kernel change. (The run surfaced the documented
   §10 trap again — a stale runtime-native archive linked old symbols; archives
   rebuilt in both profiles, full examples suite re-verified.)
3. Elementwise ops on device-resident tensors — **done**: binary arithmetic and
   every comparison dispatch on storage, computed by generated PTX monomorphized
   per (op, rank) — the modulo decomposition unrolled at generation time,
   registers throughout. Byte-exact against the CPU oracle element for element,
   no tolerance anywhere: exact IEEE operations have no ordering freedom, the
   strongest possible first family. Broadcasting, size-one axes, rank-0 scalars
   and rank-3 walks proven through the odometer mathematics; mixed devices
   refuse in plain words; 8/8 engine parity tests on the GTX 1650. Found in the
   doing: PTX hex float literals take a `0f` prefix — the driver JIT rejects
   anything less exact, exactly as it should.
4. cuBLAS contraction and PTX reductions — **done**. Data movement first:
   `arrange` runs on-device as a monomorphized gather kernel (transpose,
   expansion through zero strides, size-one axes — bit-exact trivially, a copy
   is a copy). Contraction canonicalizes on-device — the gather does it without
   a host round-trip — then one strided-batched cuBLAS `sgemm` through the
   transpose duality; within-documented-tolerance against the CPU oracle
   (cross-device ordering is real here, exactly as the ADR anticipated) and
   run-to-run byte-exact, because cuBLAS determinism is pinned, not assumed.
   Reductions are bit-exact *even cross-device*: canonicalize reduced-axes-last
   (the gather again), then one thread per output element summing its now
   contiguous fiber in the CPU's own addition order — the proof that
   canonicalization preserves exactly that order is written in the source,
   and the interleaved-axes case is the test that pins it. 19/19 engine tests
   on the GTX 1650.
5. Coverage of the training surface measured from tiny-gpt's op census —
   **forward and backward done on device**. The census was re-measured on a
   2-step probe rather than trusted from memory: every forward op it names is
   on device — unary math (exact members byte-exact, transcendentals on the
   hardware approximation units with measured tolerances), softmax as a fiber
   kernel in the CPU's accumulation order, gather/narrow/concat through one
   three-block decomposition insight, split_axis sharing the allocation
   outright, argmax with the CPU's exact tie-breaking, fused cross-entropy
   composed through the bit-exact reduction. 37/37 engine tests. Deliberately
   not here: `iota`/`causal_mask` are creation ops — placement is the next
   slice's policy question, not this one's — and `conv` belongs to vision,
   never exercised by the transformer. The backward half is done too — the
   harder half, because backward read data directly where the forward never
   did: unary rules as generated ternary kernels in the CPU's exact arithmetic
   order, softmax backward fiber-for-fiber, cross-entropy backward, gather's
   scatter scanning in the CPU's exact accumulation order (bit-exact; atomics
   refused — determinism is the law), movement backward sharing allocations,
   the tape seeding itself on the loss's device. One placement decision
   landed here because backward could not run without it: a rank-0 CPU scalar
   is a pure value, not a placement — it promotes across the bus, one word,
   documented in the dispatch. 41/41 engine tests; attention-shaped backward
   completes end-to-end on device.
6. Device semantics at the language level — **done**. Explicit selection
   first, exactly as planned: `galva run --device cuda` creates every tensor
   on the GPU through the one honest funnel (`Tensor::raw`), compiled
   binaries select with `GALVA_DEVICE=cuda`, and the interpreter's and
   runtime's hand-written data accesses were migrated category by category —
   optimizer updates compose through the engine in bit-exact arithmetic
   order, metadata relabels share allocations, printing and `.item()` are
   explicit documented crossings. tiny-gpt trains end-to-end on the GTX
   1650: loss 4.17 → 2.10 over 2000 steps against the CPU oracle's 2.02,
   trajectories diverging exactly as chaotic amplification of tolerated
   per-op differences predicts. The first measurement, honestly reported,
   had the CPU winning 21.9 s against 46.2 s — thousands of tiny kernel
   launches dominating. Slice 7's fixes reversed it completely: after the
   cuBLAS handle caching and the fused optimizer, CUDA wins on every
   measurement of record — and so **`auto` flipped, measured exactly as
   SPEC §9 says it must**: the default placement probes device 0 lazily at
   first creation and keeps it when it opens, the CPU otherwise. The full
   policy matrix is pinned byte-exact in the examples suite — auto lands
   where explicit CUDA lands, the environment selects in compiled binaries,
   and within-device cross-engine byte-exactness holds on both devices at
   once. Golden tests pin `--device cpu` in words where their oracle is the
   CPU's bytes — machine-independent by construction, as they always should
   have been.
7. Fusion — measured first, exactly as the slice demands, and the measurement
   rewrote the plan in the open. The census on device showed contraction at
   63.7% of wall time, not elementwise chains; a microbenchmark isolated the
   root cause to one line — the cuBLAS handle was created and destroyed per
   contraction, ~230 microseconds of heuristics against microseconds of math.
   Caching it per thread made tiny contractions 23x faster and tiny-gpt
   end-to-end 4.5x faster: 48.6 s to 10.7 s, which is 2x faster than the CPU
   oracle (21.9 s) — the crossover the auto policy was waiting for, reached
   without any fusion at all. The caching allocator landed the same day.
   Elementwise-chain fusion was then measured honestly against the new
   distribution: the chains total about 18% of op time while launch overhead
   itself — roughly 3 microseconds times ~1240 kernel launches per step —
   is the dominant cost of the whole run. Fusing the chains would attack the
   smaller term; the structural lever is reducing launches wholesale
   (CUDA Graph capture of the static training step), which is its own
   careful engineering.

   The scaling probe then settled what the fusion budget is worth spending
   on: at toy sizes the GPU merely ties the CPU (launch-bound), and the
   ratio widens sharply with model width — launch overhead is a small-model
   artifact, arithmetic dominates real ones. The reproducible curve lives
   in `benches/scaling.sh`; the exact ratios move as fusion lands, the shape
   never does. The one fusion the
   measurement justified was the optimizer step itself: twelve elementwise
   kernels per parameter per step, 18-20% of all launches, exactly the kind
   of chain fusion is for. **Done**: `adamFused` is a primitive of the shared
   engine — same operations in the same order per element, byte-identity
   against the unfused composition proven in `galva-tensor/tests/adam.rs` on
   both devices, constants narrowing through the f64 path the language
   itself uses. Measured the standing way (`benches/adam-fusion.sh`, one
   binary, alternating arms): CUDA tiny-gpt 1.31 s to 1.04 s, -21%, every
   repetition consistent; CPU a wash, honestly reported. std/optim.gva keeps
   the composition written out line by line as the readable reference the
   fusion is proven against — Galva's optimizer stays Galva you can read.

   What remains open is the wholesale lever: CUDA Graph capture of the
   static training step, and the IR-driven fusion ADR 0016 originally meant
   by this slice. Both are large-model performance engineering — at the
   sizes where they pay, the language is in M11's territory (multi-GPU,
   checkpointing, real transformer workloads) — and both are sequenced
   there openly rather than rushed here: the exit criterion of this
   milestone is correctness, and it is met. Moussa approved the move to M11
   on 2026-12-25.

8. The readiness audit before M7 (2026-12-25) — **done**. A second look at M0–M6
   beyond the green suite found real defects, all fixed: running out of GPU memory
   crashed programs instead of reporting an error; `GALVA_DEVICE=cuda` without a GPU
   and misspelled values were silently ignored; the cross-device tolerance was
   ambiguous near zero (ADR 0017 §2 now has one formula, asserted by every
   single-operation test); convolutions had no GPU tests and gradients no
   finite-difference checks on the GPU (all 16 gradient checks now run on both
   devices); `images`, `batched`, `shuffled`, `zeroGrad`, `softmax` as a method,
   `.shape` and list interpolation did not compile; `E0301` was undocumented. Every
   `unsafe` block now carries its justification, enforced by a lint, and programs for
   later milestones moved to `examples-planned/`.

**Exit:** the M4 GPT trains on the GTX 1650 dev machine; parity with the interpreter within
documented tolerances (cross-device `|cpu - gpu| <= 1e-6 + 1e-5 * |cpu|` per operation —
within-device parity stays byte-exact). **Met** — tiny-gpt trains end-to-end on the GTX 1650 (loss 4.17 →
2.10 over 2000 steps), per-op parity proven in the 44-test engine suite on real hardware,
within-device determinism verified empirically byte-identical five days apart, and the
compiled binary on CUDA is byte-exact against the interpreter on CUDA — the strongest reading
of the promise. Speed, published honestly as planned: CUDA beats the CPU oracle 2x on the
standing workload after the fusion campaign (`benches/device-times.sh`), and 3x at
dim-128 scale.

## M7 — Learning debugger ✅

- `galva explain`, `watch` sentinels, first-NaN localisation in forward and backward,
  snapshots and `replay`, terminal views. (Local web views left the scope on
  2026-12-25 — Moussa: it is a programming language, the debugger is a terminal
  instrument. ADR 0018. Snapshots are sequenced out as future work by the same ADR:
  they are a cost optimization of the replay — start mid-run instead of from zero —
  and change cost, never semantics, so the deterministic re-execution shipped without
  them.)

Slices, architecture in ADR 0018:

1. Live output — `print` streams immediately; a program that errors no longer
   swallows everything it printed. Debugger prerequisite and a fix on its own.
2. Provenance — tape nodes record source sites in watch mode; steps count by
   `backward()` calls; layer context rides the run stack.
3. First non-finite in forward — CPU scan, fault-injection tests first, cost
   measured against the SPEC budget and published either way.
4. Backward localization and gradient norms — exploding-gradient sentinel.
5. GPU detection — device-side, fused, measured.
6. `galva explain` — the anatomy: layer tree, shapes, parameter counts.
7. Dead-unit and router-collapse sentinels; the injected-fault suite is the
   exit criterion and is written first, not last.
8. `galva debug` — deterministic replay: the failing step re-executed and
   dumped, byte-identical by determinism, not by capture.

**Exit:** injected faults (exploding gradients, NaN, dead units, router collapse) are each
detected and reported with the layer, step and source line.

## M8 — Editor tooling for Galva Studio — resequenced (ADR 0020)

Resequenced 2026-12-26 with Moussa's approval: the VS Code extension is removed —
Galva Studio, the dedicated IDE, is the editor future. The remaining tooling has
exactly one client, Studio, which does not exist in code yet — so this work is the
first brick of Studio construction, not a milestone with no user. M9 starts first.

When Studio construction begins, in the same change as its first consuming feature:

- Language server: diagnostics, hover with shapes, go to definition, formatting.
- Machine-readable output of `watch`, `explain` and `debug` — the terminal stays
  the first and complete surface (ADR 0018 amended), the IDE consumes structure.

## M9 — Brain-inspired computation

- `neuron`, populations, `network`, `connect`, `simulate`, STDP, surrogate-gradient training.

## M10 — Modalities and deployment

- Vision, audio, video axes, RL environments and `agent`, WASM/WebGPU target, `serve`.

## M11 — Large models

- Checkpoint loading (safetensors, MXFP4), `spread` across GPUs, KV-cache derivation,
  GPT-OSS generation.
- User-written kernels (SPEC §14): `kernel`/`parallel` compile to device code. They
  live here because they share the fusion milestone's foundation — compiling a
  per-element tensor program to PTX is the same machine cross-op fusion needs —
  and because the need for a hand-written kernel appears exactly at these scales.
  Assigned 2026-12-25 with Moussa's approval.
- The performance levers M6 measured and sequenced here openly: CUDA Graph capture of
  the static training step (launch overhead is the dominant cost at small sizes, ~3 us
  times ~1000 launches per step after the Adam fusion) and IR-driven cross-op fusion
  into GPU kernels (ADR 0016's plan, waiting on the IR both share).

**Exit:** `examples-planned/gpt-oss.gva` loads, checks and generates; `spread` runs a model
across the dev machine's GPUs (inherited from the original M2 exit criterion).
