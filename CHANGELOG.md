# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project
uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

### Added — M10.2: time-varying drives — every modality can spike

- **`simulate`'s `input:` accepts tensors with a `time` axis** — one element
  consumed per simulation step, the non-time axes mapped onto the neurons
  row-major (population size, or 1 to broadcast). Shorter `time` axes and
  mismatched channel counts are errors in plain words. Constants keep their
  meaning unchanged. This is the bridge from every modality to spiking
  computation: `audio("voice.wav")` → `spectrogram` → `input: {ears: spec}`
  drives neurons with real recorded signal, step-aligned by choosing `step:`
  on the data's rate. Verified against the physics: a half-sine drive fires
  inside the driven window and nowhere else; a 128-bin spectrogram of a real
  WAV drives 128 neurons. Encoding stays userland — the language never picks
  your neuroscience.
- **`abs` on tensors** — elementwise, differentiable almost everywhere
  (subgradient 0 at exactly 0, the standard choice — note `f32::signum(0.0)`
  is 1.0, so the rule branches explicitly). The L1 loss of the codec
  literature, `sum(abs(melSpectrogram(yhat) − melSpectrogram(y)))`, trains
  end to end — verified converging in the interpreter, gradient checked
  against finite differences on CPU and CUDA, byte-exact natively.
- **`melSpectrogram` — the perceptual frequency axis, differentiable end
  to end** (ADR 0027). Power spectrum contracted into triangular mel filters
  (librosa/Slaney: `mel(f) = 2595·log10(1 + f/700)`), `rate:` required in Hz
  because mel is physical. The gradient flows through the filterbank
  transpose, the power derivative and the inverse FFT back into the waveform —
  the reconstruction loss of the entire codec literature trains in Galva.
  Verified against finite differences, byte-exact natively, and physically:
  a 440 Hz sine lands in the mel band spanning 369–620 Hz.
- **Causal convolution, dilation and `upsample` — the codec spine**
  (ADR 0026). `padding: causal` pushes each sliding axis's whole span to the
  past — the output at `t` never depends on input after `t`, the streaming
  property every real-time temporal architecture needs; `dilation: n` spreads
  the kernel taps `n` positions apart; `upsample(x, factor: n, over: time)`
  repeats positions nearest-neighbour, the decoder half paired with a
  smoothing convolution. All differentiate (finite-difference-verified) and
  compile byte-exact natively. This is the first codec-slice of the audio
  study (`docs/research/audio-codecs.md`): general machinery any temporal
  architecture is made of — Galva ships primitives, never data or weights.
- **`train`'s per-example `input:` accepts the same temporal drives**
  (ADR 0025) — a constant, or a tensor carrying a `time` axis consumed one
  frame per step, with the same axes, sizes and plain-word errors as
  `simulate`. The drive is data, not a parameter: each frame enters the
  step's trace as a constant, so the existing adjoint sweep is untouched —
  the two paths share one drive implementation and cannot drift apart.
  `audio` → `spectrogram` → `train` is now a complete supervised SNN
  pipeline: the suite trains a 2-neuron driver population on two classes of
  2-channel pulse waveforms and asserts both evaluation losses beat ln(2).

### Added — M10.1: modality axes — audio and spectrograms

- **`audio(path)`** reads WAV files (PCM 8/16/24/32-bit, IEEE-float, mono or
  stereo) into `[time, channels]` — or `[batch, time, channels]` for a
  directory or glob, with mixed-length clips a plain-words error. Compressed
  formats are errors naming what the file actually is.
- **`spectrogram(x, window:, hop:)`** — a Hann-tapered sliding window over
  `time` (the same sliding semantics as convolution) yielding `window/2`
  magnitude bins on a new `freq` axis. Radix-2 FFT implemented once in the
  shared tensor engine: interpreter and compiled binaries emit identical
  bytes — verified by a parity test on a real WAV fixture.
- The modality contract stays what it has always been: axis *names* —
  `time`, `freq`, `height`, `width`, `channels`, `batch`, `tokens` — so
  cross-modality nonsense fails statically with no special-casing (ADR 0024,
  SPEC §6.5.1). Verified against the physics: a 440 Hz sine peaks at its
  analytically correct bin.

### Added — M9.7: surrogate-gradient training of spiking networks

- **`train(brain, examples, output:, duration:, step:, lr:, epochs:,
  readout:, surrogate:, target_rate:, rate_penalty:)` — surrogate-gradient
  BPTT, SPEC §12.5.** The forward pass simulates true spikes; the backward
  pass backpropagates through time with the Heaviside replaced by a smooth
  surrogate — the literature standard. What no framework can do: the
  gradients flow through *the user's own `each step`/`when` equations*,
  differentiated exactly in forward-mode dual numbers — any neuron a user
  can declare is trainable, structurally, with no autograd ops in C++.
- **Readout the literature's way.** The output population is non-spiking
  leaky integrators (a `neuron` without `when`); logits read from the first
  declared state member, `readout: max` (Zenke's max-over-time) or `sum`;
  cross-entropy loss, plain deterministic SGD.
- **`surrogate:`** — `fastSigmoid` (default), `arctan`, `triangular`, each
  with `beta:`/`gamma:` overrides.
- **`target_rate:`/`rate_penalty:` — firing-rate regularisation**, the
  field's documented answer to the dead-neuron failure mode (Zenke &
  Vogels; Nowotny's EventProp work): spiking populations receiving
  synapses are pulled toward a target spike count per example.
- **`rand` in `connect` pair expressions** — a per-pair uniform draw,
  deterministic under `seed:`. Required for learning at all: identical
  weights cancel the upstream gradient exactly (softmax logits sum to
  zero), so symmetry must break — the fluctuation-driven initialisation
  literature's prescription is expressible as `weight: W * (a - rand)`.
- **Verified the repository's way**: the smooth part of the gradient
  against central finite differences to 1e-6; learning asserted on the
  weights themselves and on loss below chance; XOR — unlearnable without
  the hidden layer — converges to confident classification of all four
  classes.

### Added — M9.5: galva.brain and the microcircuit example

- **`std/brain.gva` — canonical neurons in plain Galva.** `use galva.brain`
  (or the bare `use galva` prelude, which now includes it) brings in `LIF`,
  the leaky integrate-and-fire neuron declared with exactly the userland
  syntax the docs teach — pillar 5's promise kept for the brain-inspired
  surface too: the library is readable Galva, and your own neurobiology is
  a copy away.
- **`examples/neurons.gva` — the milestone's exit artifact runs.** A
  cortical microcircuit in sixty lines: excitatory and inhibitory
  populations on grids, connection probability falling off as a gaussian of
  `dist`, plastic excitatory synapses, inhibitory brake, input injection and
  the spike count per population — 384 excitatory and 96 inhibitory spikes
  in 200ms, byte-identical across runs. The test pins what a spiking example
  honestly can while the compiled backend is pending: the oracle runs it,
  both populations are alive (a silent sheet would make the example a lie),
  and the determinism every result relies on is exact.

### Added — M9.6: STDP — synapses that learn

- **`learning: stdp()` makes a connection plastic.** The pair-based
  spike-timing rule of Bi & Poo (1998) in the nearest-spike form the
  literature simulates: causal pairings potentiate, anti-causal depress,
  both exponentially in the timing difference. `stdp(tau_plus: 20ms,
  tau_minus: 20ms, a_plus: 1%, a_minus: 1.05%, max: 200%)` — the literature's
  defaults, amplitudes as fractions of the synapse's initial weight so the
  rule is exact in whatever quantity the user's weights mean, weights
  hard-bounded in `[0, max · w₀]` so a synapse never inverts and potentiation
  saturates. Updates apply at spike time, after the spike's own deliveries
  are fixed: a potentiated synapse carries its new weight from the next
  spike on, and learned weights persist across `simulate` calls — a network
  can be taught in one phase and probed in the next.
- **Verified at both levels honesty requires.** Behaviorally: the classic
  demonstration — a subthreshold synapse, causal pairing for three seconds,
  then a probe phase where the target fires only if learning happened, with
  the no-learning control staying silent. Arithmetically: one controlled
  pairing, spike times measured from the recording itself, the weight change
  compared against Bi & Poo's exponential to 1e-15.

### Added — M9.3: geometry — neurons positioned in space, connectivity by distance

- **Populations can be positioned.** `LIF * 800 at grid(20, 40, spacing:
  100um)` lays the population row-major on a rectangular grid whose positions
  are distances in biology's units. `at` produces a positioned copy — the
  population value it was built from stays what it was — and a grid too small
  for its population is an error that says so.
- **`dist` inside `connect`.** The expressions for `chance:`, `weight:` and
  `delay:` are evaluated per candidate pair with `dist` — the distance
  between the two neurons — in scope: `weight: 4000mV * exp(-dist / 50um)`
  connects nearby neurons densely and distant ones sparsely, `delay: dist /
  (1m / 2s)` makes conduction time follow the axon length. The test suite
  verifies the physics behaviorally: with distance-attenuated weights only
  the near target ever fires, and with distance-proportional delays the far
  target fires exactly one step later. `dist` exists only inside those
  expressions — anywhere else the checker rejects it as an unknown name, and
  using it with an unpositioned population is a runtime error naming the
  missing `at`, positions being runtime values no static check can know.
- **Scalar math in the interpreter.** `exp`, `log`, `sqrt`, `sin`, `cos`,
  `tanh` and `sigmoid` now evaluate on plain numbers — the geometry
  expressions of SPEC §12.2 are scalars, and the spec's own examples must
  run.

### Added — M9.4: connect — synapses carry the spikes

- **`connect` wires networks.** `brain.connect(excitatory, inhibitory,
  chance:, weight:, delay:, seed:)` considers every pair of neurons, keeps a
  synapse with probability `chance` drawn from a seeded deterministic
  generator — same seed, same network, every run — and delivers each spike's
  weight into the target's input for the step it arrives. Delays are
  conduction times rounded to whole steps; a spike never affects its own
  step, so causality is exact: in the test suite the target's spike lands
  precisely one timestep after its driver's. `network` introduces its
  population names in the calling scope — the declarative reading SPEC §12
  always implied, now written explicitly — so `brain.connect(excitatory, …)`
  is ordinary resolution, in the checker as in the interpreter. Connecting a
  foreign population is an error in plain words, `chance: 0%` connects
  nothing, and impulse semantics are the spec: synaptic filtering is the
  user's model, written in the dynamics, because the language does not pick
  your neurobiology for you.

### Added — M9.1/M9.2: neurons live, spike and refract, verified against physics

- **Spiking neurons run in the interpreter.** A `neuron` declaration is a
  type: state members, `each step dt` dynamics, `when` events. `LIF * 800`
  is a population, `LIF(tau: 10ms)` the type with a parameter rebound,
  `network(name: population, …)` the simulatable whole, and
  `brain.simulate(duration, step:, input:, record:)` the fixed-step clock of
  ADR 0022 — input summed, dynamics, events, recording, in this order, every
  step, for every neuron. `spike()` emits, `pause(2ms)` refracts the neuron
  with its input lost, and `record: [spikes]` returns the raster as plain
  Galva values — `{time, population, index}` in firing order. External drive
  enters through `input:`; a network with no drive does nothing, which is the
  biology. Nothing here is magic: the correctness oracle is verified against
  closed-form physics — the LIF voltage trace and frequency-current curve are
  analytically known, and the suite asserts exact spike counts and times
  against them, plus below-threshold silence and per-neuron independence.
  `when`/`each step` outside a neuron and `spike`/`pause` outside a running
  simulation are errors in plain words. Synapses (`connect`), STDP, surrogate
  gradients and the compiled backend are the next slices; SPEC §12.3 now
  specifies input injection and what `simulate` returns.

### Added — M9 begins: units execute (ADR 0021, ADR 0022)

- **Quantities run.** A number with a unit is no longer rejected at runtime:
  `print(20ms + 5ms)` prints `0.025`. Units are erased at runtime — a quantity
  is a plain float normalized to SI base units where it is evaluated, in the
  interpreter and in compiled binaries alike, byte-exact between the two. The
  compile-time dimension checking of M2 is unchanged and remains the whole
  point: nothing is re-verified while running because nothing needs to be. One
  segmentation implementation in `galva-syntax` now serves the checker (which
  reads dimensions) and both engines (which read scale factors), so the two
  can never disagree. The simulation semantics for what comes next — fixed
  timestep, step ordering, refractory periods, hardware-neutral events — are
  decided in ADR 0022, and SPEC §12 gains the geometry of positioned
  populations and distance-dependent connectivity before any of it is built.


### Fixed

- **The standard library resolves everywhere.** A program written outside the
  Galva source tree — a user's first model in their home directory — was told
  `E0115: there is no standard library here`: the search only walked up from
  the program, so `use galva` only worked inside the repository clone. The
  resolution of SPEC §15 is now explicit (ADR 0019): `GALVA_STD` first, then
  the project's own `std/` walking up, then `share/galva/std` beside the
  executable, then walking up from the executable itself — the binary built in
  `target/` finds the checkout's library from anywhere. One program has one
  standard library, found once, never a mix of modules from several places;
  the search lives in one shared implementation the checker, the interpreter
  and the LLVM backend all use, instead of three copies that could diverge.

### Changed — M8 resequenced for Galva Studio (ADR 0020)

- The VS Code extension is removed from the roadmap: Galva Studio, the
  dedicated IDE, is the editor future. The language server and the
  machine-readable debugger output are resequenced — they become the first
  bricks of Studio construction rather than a milestone with no user, and M9
  (brain-inspired computation) starts first. ADR 0018's terminal-only decision
  is amended: the terminal stays the debugger's first and complete surface,
  with the IDE as a client on top.

### Added — M7, the learning debugger (ADR 0018)

- `print` streams as it happens. A program that errors no longer swallows
  everything it printed, and a long training run shows its progress live.
- `watch` — the first sentinel, on by default in the interpreter. Every tensor
  the engine produces is checked for NaN and Inf where it is born; the first
  non-finite value stops the run with a report naming the step, forward or
  backward, the operation, the layer being run and the exact source line, in
  plain words — one root cause, never the downstream cascade. `--debug off`
  (or `GALVA_DEBUG=off`) disables it entirely. Compiled binaries carry no
  debugger yet — the interpreter is where learning is debugged in M7.
- The scan is fused into the arithmetic loops themselves: `--debug off` does
  not contain the counting code. On GPU the scan runs where the values live —
  finite-checks fused into the generated elementwise kernels, a standalone
  reduction behind cuBLAS contractions and the backward kernels, one
  synchronization per step instead of one copy per operation; gradient norms
  are reduced on the device in one batched kernel per step. Detection is
  deferred to the step boundary, never in identity: the report names the same
  operation, layer, counts and source line as the synchronous CPU scan, and
  the backward CUDA paths are covered exactly like the forward ones.
  Measured cost (`benches/watch-cost.sh`, tiny-gpt 200 steps): **CPU +22%,
  CUDA +9,5%** — the CUDA overhead cut from +163% of the transitional design
  to near the SPEC's few-percent budget, with the remaining consolidation
  published in ADR 0018 rather than hidden.
- `galva explain file.gva` — the anatomy of a model. The program runs in
  explain mode: layer construction is recorded, `train` is a no-op (data
  loading runs, so the shapes are real), and the tree prints at the end —
  members in declaration order, shapes with their axis names, per-member
  and total parameter counts, exactly the parameters `train` itself would
  move. A program that builds no layers says so in plain words. The
  program's own `print` output is silenced in explain mode: execution is
  partial by design, so anything printed there would describe a run that
  did not happen — the anatomy is the output, whole and clean.

    m — XorNet — 33 parameters
    ├─ first — Hidden — 24
    │  └─ lin — Linear — 24
    │     ├─ w [dimIn=2, dim=8] — 16
    │     └─ b [dim=8] — 8
    └─ second — Linear — 9
       ├─ w [dimIn=8, dim=1] — 8
       └─ b [dim=1] — 1

- `galva debug` — the replay runner. Re-execution is deterministic, so the
  replay needs no capture machinery: the same fault fires at the same step,
  and the report grows the autopsy — what each input of the producing
  operation was made of, measured once at the fault:

      inputs at the fault:
        input 0 — produced by `mul` [dim=3]: all finite, min 2, max 180, mean 62.6667

  Every sentinel report ends with the exact command — `replay this step:
  galva debug <file>` — because the answer to "why did this diverge" is
  read, not guessed. CUDA inputs are copied back for the autopsy: the copy
  is replay's cost, never watch's, and the documents say so.
- The statistical sentinels: dead units and router collapse. A `relu`
  output exactly all-zero for 10 consecutive steps cannot fire again — its
  gradient is exactly zero forever — and the report says so with the step,
  the layer and the line:

      watch: dead relu — step 9, in layer `DeadNet`, at net.gva:13: the output
      has been exactly all-zero for 10 consecutive steps — these units cannot
      fire again, their gradient is exactly zero forever.

  A softmax saturated near one-hot (mean row sum-of-squares 0.99) for 10
  consecutive steps is router collapse, reported the same way. Both are
  warnings that disclose their own thresholds — evidence, not certainty —
  both are read once per step over only the tensors they are about, and
  healthy training stays silent on both, tiny-gpt included.
- Gradient health is watched per step: after each backward pass, the norm of
  every named parameter gradient. A norm beyond both an absolute floor and
  a large multiple of its own running median is reported once, with its
  numbers — `watch: exploding gradient — step 9, `w`: norm 3.9e5, 243× its
  running median` — and the run continues: a spike is evidence, not
  certainty. Healthy training stays silent; the injected-fault suite proves
  both directions.


### Fixed — readiness audit of M0–M6

- Running out of GPU memory is now an ordinary error in both engines. It gives the
  size that did not fit and how to run on the CPU. It used to crash the program.
- `GALVA_DEVICE=cuda` without a working GPU, and unknown `GALVA_DEVICE` values, are
  errors. Both were silently ignored. `--device auto` now overrides the environment.
- `galva run` rejects unknown options and a second file path instead of ignoring them.
- The cross-device tolerance is one formula, `|cpu - gpu| <= 1e-6 + 1e-5 * |cpu|`
  per element of one operation (SPEC §9, ADR 0017). The previous wording did not say
  what happened near zero, where `sin` and `cos` exceeded the relative bound.
- `benches/adam-fusion.sh` labeled a GPU run as its CPU bit check; each device is now
  selected explicitly.
- Documentation that contradicted the compiler: the SPEC header and the README called
  shipped features unbuilt, the site said `layer`, `train` and CUDA did not exist, and
  a "4.9x" GPU figure had no benchmark behind it. The published tiny-gpt losses did not
  match what the command prints; they are now measured with `--device cpu`.

### Added — readiness audit of M0–M6

- These compile natively, byte-exact with the interpreter: `images(path)`,
  `x.batched(n)`, `x.shuffled(seed:)`, `x.zeroGrad()`, `x.softmax(over:)`, `x.shape`
  and list interpolation. `full(shape, value:)` now works in the interpreter too.
- `E0301`, the native compiler's refusal, is documented. A test now fails if any
  diagnostic code lacks a wrong program or a section in the English and French docs.
- GPU tests for convolutions, and every finite-difference gradient check now runs on
  the GPU as well as the CPU.
- A lint requires a `SAFETY` comment on every `unsafe` block.

### Changed — readiness audit of M0–M6

- Programs written against the target design moved from `examples/` to
  `examples-planned/`. Everything left in `examples/` checks and compiles, enforced by
  tests. `examples/hello.gva` is a new program that runs today; the GPT sketch it
  replaces is `examples-planned/hello-gpt.gva`.

### Changed — M6: `auto` is the device policy, measured as SPEC §9 demands

- The default placement flipped to the measured policy: the GPU when one
  opens, the CPU otherwise — lazy at first tensor creation, silent on
  fallback. CUDA beats the CPU oracle on every measurement of record, toy
  sizes included (2x on the standing workload, 3x at dim-128 scale and
  widening — benches/scaling.sh), so
  the SPEC's target state is now the behavior. Explicit selection always
  wins: `--device cpu|cuda`, then `GALVA_DEVICE` (`cpu` honored as well as
  `cuda`), then `auto`. The device-policy matrix is pinned byte-exact in
  the examples suite — auto lands where explicit CUDA lands, within-device
  cross-engine byte-exactness on both devices at once — and golden tests
  pin `--device cpu` where their oracle is the CPU's bytes.
- Convolutions cross honestly on device runs: not yet implemented on the GPU
  (the vision milestone's kernels), they copy operands down, compute bit-for-bit
  on the host and return results to the operands' device — programs mean the
  same on every machine, verified byte-identical on learn-conv between
  `--device cpu` and `auto`. The op census counts every crossing; training
  vision at scale pins `--device cpu` until M10.

### Added — M6 slice 7: the fused Adam primitive, bit-exact by proof

- `adamFused(p, m, v, lrT)` — one Adam step fused in the engine, behind
  `galva.optim`'s `adam()`: twelve elementwise kernels per parameter step
  become one on device. Per element the same operations in the same order as
  the composition it replaces, byte-identity proven in
  `galva-tensor/tests/adam.rs` on both CPU and CUDA — fusion never means
  approximation. Constants narrow through the f64 path the language itself
  uses, which the implementation documents as non-negotiable. Measured the
  honest way (`benches/adam-fusion.sh`, same binary, same session,
  alternating arms): CUDA tiny-gpt 1.31 s to 1.04 s (-21%), CPU a wash —
  at toy sizes the optimizer was launch overhead, at real sizes arithmetic
  dominates everything. Both engines, both devices: the interpreter dispatches
  the builtin, compiled programs call `galva_rt_adam_fused`.

### Performance — M6: the crossover, reached by measurement

- The cuBLAS handle is cached per thread instead of created per contraction:
  tiny contractions 23x faster (233 us to 10 us at tiny-gpt shapes),
  tiny-gpt end-to-end on CUDA 48.6 s to 10.7 s — 2x faster than the CPU
  oracle, which takes 21.9 s. Device memory allocation is cached in buckets
  and recycled per step instead of synchronizing the stream per operation.
- The measurement discipline held both ways: elementwise-kernel fusion was
  analyzed and honestly deferred — launch count, not elementwise chains,
  dominates the remaining runtime (ROADMAP M6 slice 7 records the numbers).

### Added — M6 slice 6: device semantics at the language level

- `galva run --device cpu|cuda` selects where tensors are created for the
  whole run; compiled binaries select with `GALVA_DEVICE=cuda` (SPEC §9).
  tiny-gpt trains end-to-end on CUDA: 2000 steps, loss 4.17 → 2.10.
- Measured, honestly: at tiny-gpt's size the CPU is faster (21.9 s vs
  46.2 s) — launch overhead and per-op allocation dominate — so `auto`
  stays CPU-first until slices 7–8 move the crossover.

### Added — the fusion campaign's second round, measured to completion (M5)

- The census (`GALVA_TENSOR_CENSUS=1`) now splits forward and backward
  (`b_*` rows) — the measurement that decided the campaign: backward's
  graph machinery costs nothing measurable, its 38% is almost entirely
  leaf kernels, so compiler-level IR fusion has no CPU upside left on the
  standing workload. Recorded in ADR 0016; the tensor IR is sequenced to
  M6 where fusion into GPU kernels is the dominant lever.
- Row-parallel contraction: at or above 2²² MACs the matmul splits rows
  across a rayon pool — every output element accumulated by exactly one
  worker in its exact sequential order, bit-for-bit identical whatever the
  scheduling, pinned by direct bit-identity tests. Measured same-binary:
  1.8× at 256³, 2.1× at 512³; tiny-gpt's matmuls are a hundred times under
  the wash point and neither gain nor lose. `GALVA_SEQ_MATMUL=1` is the
  honest A/B lever.
- Negative results documented in `benches/README.md`, not hidden: per-row
  parallel task granularity lost to sequential, and the strided-copy
  elimination — the census's remaining suspect — measured 20% slower and
  was reverted unmerged. The canonicalization copy is the optimization.

### Added — the website reaches its own performance law, measured (M0)

- The M0 exit criterion "Lighthouse ≥ 95" had never been measured; the first
  measurement gave 75/92. Repaired at the root, verified on the production
  build in repeated runs in both languages: performance 97–100, accessibility
  100, best practices 100, SEO 100 — every category at or above the bar in
  every run, EN and FR.
- The hero animation now renders in a **Web Worker** through
  `OffscreenCanvas`: every frame is produced off the reader's main thread,
  with the main-thread path kept as a fallback. The measurement trail that
  forced the architectural fix instead of a cosmetic one is the honest kind:
  throttling and deferring frames was not enough while a full-viewport canvas
  redrawn thirty times a second sat on the main thread.
- Font preloads on the landing (the mono face was the critical-path bottleneck
  for first paint), `content-visibility` on below-fold sections, canvas raster
  capped at 1× device pixel ratio — ambient line-art does not need retina
  pixels.
- Accessibility repaired for real, not for the score: the tertiary grey
  `#67676f` failed WCAG AA on the site's own surfaces — a violation of the
  design law's "real contrast" — and is now `#85858d` (≥ 4.9:1 everywhere);
  the misused `role="tablist"` on the diagnostics switcher is gone (the
  native radio group already carries the right semantics).
- `robots.txt` and a sitemap now exist — both were required by §8 and missing.

### Added — contraction and reductions run on device (M6, slice 4)

- `arrange` — transpose, expansion, size-one movement — is a generated gather
  kernel on CUDA tensors: data movement without a host round-trip, bit-exact
  by construction. This is the enabler for everything else: contraction's
  canonicalization now happens on-device.
- `contract` dispatches to strided-batched cuBLAS `sgemm` through the
  column-major transpose duality — no transposition ever materialized.
  Cross-device parity inside the documented tolerance (accumulation order is
  genuinely the library's own), run-to-run byte-exact, batched and
  transpose-heavy layouts included.
- `sum`/`mean` are byte-exact even across devices — the strongest result of
  the slice: arrange reduced-axes-last on device, then one thread per output
  element sums the contiguous fiber in the CPU's exact addition order. The
  proof that canonicalization preserves the reduced axes' accumulation order
  is written in `cuda.rs`, and the interleaved `[a, r1, b, r2]` case is the
  test that would catch a violation.
- PTX lessons recorded: hex float literals take the `0f` prefix, register
  range declarations are assembler-law not memory — `ptxas` rejects both
  mistakes offline, which is why every kernel shape passes through it.

### Added — the first real math runs on the GPU (M6, slice 3)

- Elementwise binary ops — `+ − × ÷` and all six comparisons — execute on
  CUDA-resident tensors through generated PTX, monomorphized per operation and
  rank: the flat-index decomposition is unrolled at generation time, so kernels
  hold registers, never local-memory arrays. One generalized kernel shape covers
  same-shape, broadcasting, size-one axes and rank-0 scalars alike — stride
  zero says it all, exactly as the CPU odometer does.
- Parity is byte-exact, not approximate: elementwise IEEE operations have no
  ordering freedom, so GPU results match the CPU oracle bit for bit — proven in
  8/8 engine tests on the GTX 1650, multi-block launches and rank-3 walks
  included. Mixed-device operands are refused in plain words — never a silent
  transfer, per ADR 0017.
- `to_cuda` is the explicit host-to-device boundary: movement is a hard edge
  of the autodiff graph, documented as data entering the program.

### Changed — tensors are device-resident by design (M6, slice 2)

- `Tensor.data: Vec<f32>` — public, read directly at a hundred sites — is now
  `Tensor.storage`, the `Cpu`/`Cuda` enum of ADR 0017. Every access migrated
  compiler-driven; kernels take slices after dispatching on storage; and host
  access to device memory crosses the bus through exactly one function
  (`host_copy`), so every PCIe transfer in the engine greps to one place.
  Numbers are immutable after construction in either residence — the survey
  that confirmed zero direct mutation is what made the enum a pure refactor.
- The acceptance test ran as written: 97/97 oracle-parity programs byte-identical,
  no kernel touched. The enum is exercised, not decorative: CUDA-resident tensors
  round-trip bit-exact on the GTX 1650, and reaching the CPU accessor with device
  residency panics naming the engine bug — the internal-invariant exception of §5,
  never user input.

### Added — M6 opens: the CUDA runtime stands up on real hardware (M6, slice 1)

- New leaf crate `galva-cuda` (ADR 0017): the CUDA driver API and cuBLAS load
  dynamically — binaries keep running on GPU-less machines — with `unsafe`
  quarantined in one FFI module. Devices enumerate with their real names and
  compute capabilities; memory round-trips byte-exact with exact-size copy
  discipline; PTX modules JIT at load through the driver, so malformed kernels
  fail loudly with the driver's own message. The end-to-end proof: a hand-written
  PTX kernel fills 1000 floats on the GTX 1650, read back exact — 6/6 tests,
  skipping cleanly where no GPU exists, per AGENTS.md §6.
- `mad.wide.u32` is the canonical PTX idiom for index-to-address arithmetic —
  written after `ptxas` rejected the first draft, which is exactly what offline
  assembler validation is for.

### Added — every docs code sample is now machine-verified, and the rot it found is repaired (M0/M2)

- `crates/galva-cli/tests/docs_samples.rs`: every `galva` block in the website
  documentation — English and French, classification parity enforced — is
  extracted and checked in the workspace tests. Complete programs must check
  clean; intentional errors must produce exactly their documented diagnostic
  code (runtime ones through `galva run`); fragments may be partial but never
  ungrammatical; samples marked `<!-- galva: planned -->` must *not* compile —
  so the test itself forces re-verification the day the feature lands. AGENTS.md
  §8's rule "every code sample is checked by the workspace tests" is now
  mechanical instead of aspirational.
- The harness's first run found real rot, repaired in both languages in this
  same change: `named-axes` taught a comma-separated multi-assignment that
  exists in neither SPEC nor the implementation (one honest rename per line
  now, prose included); the `concat` sample used bare axis names that the
  constructor rejects, where the sized form `axes: [tokens: 3]` is the real
  syntax; the `rope` and standard-library-layers samples referenced names no
  reader can define — both are complete runnable programs now; the manual
  training loop in `training` is a full program that provably recovers
  y = 2x + 1; the E0116 sample produced E0101 because the malformation only
  surfaces once `n` is defined.

### Changed — continuous integration retired unused, verification stays total (M0)

- The GitHub account could never run a single job (billing-locked since before
  the restoration, still locked the day after). Moussa's call on 2026-12-16:
  CI is not part of this project's workflow — the workflow file is removed.
  Nothing is unverified for it: the gate is the workspace test suite itself —
  97 parity tests byte-exact, the byte-exact compiled examples, the never-panic
  fuzzers, the wrong-program catalogue, the docs-sample harness, fmt, clippy
  strict and `cargo deny` — run locally before every push, as §10 requires.
- `ROADMAP.md` M0 converged in the same change (rule 9): the exit criterion's
  intent is recorded as met by the local gate, with the history written down
  rather than smoothed over.

### Security — build-time vulnerabilities documented as accepted risk

- `npm audit` reports six moderate advisories in the website's build-time-only
  dependency chain (`svgo` → `css-select` → `css-what`, pulled in by Astro).
  No fix exists upstream yet — even the latest `css-select` requires the
  vulnerable `css-what` range. The exposure is nil in this project's shape:
  the chain processes only the site's own static content at build time, never
  untrusted input, and nothing of it ships into the runtime bundle beyond
  optimized SVGs. Recorded here rather than hidden; re-run `npm audit` at
  every dependency upgrade until upstream closes it.

### Added — continuous integration returns, with the LLVM setup it needs (M0)

- `.github/workflows/ci.yml`: fmt, clippy strict, the full workspace test
  suite — the 97 parity tests and the byte-exact compiled examples included —
  `cargo deny` and the website build, on every push to main. The LLVM-18-less
  workflow removed in December 2026 could never pass; this one installs the
  exact noble packages the dev machine uses, and builds the release runtime
  archive before the tests so compiled-program tests link optimized kernels.

### Fixed — the compiler never crashes on malformed text tokens (M5 polish)

- Full-pipeline fuzzing (`galva-codegen-llvm/tests/fuzz.rs`): mutated valid
  programs travel the exact CLI road — parse, check, compile — and any panic
  anywhere fails the target. Reach measured, not assumed: 35% of mutations
  parse clean, 23% reach codegen. The fuzzer found two real parser crashes
  in its first seconds that five years of parser fuzzing had not: a lone
  unterminated quote panicked the text slicing (`byte range starts at 1 but
  ends at 0`), and a degenerate token ending inside a multi-byte character
  panicked on the UTF-8 boundary. Both fixed at the root — text delimiters
  are now stripped with `.get`, never by indexing.
- `AGENTS.md` converged with reality (rule 9): the crate layout names the
  real crates (`galva-eval`, `galva-tensor`, `galva-tokenizer`,
  `galva-runtime-native`), the technology table records the choices actually
  made (hand-rolled diagnostics, finite-difference gradchecks, shell
  benchmarks), `status.json`'s real path, and §5 now writes down the
  internal-invariant exception whose proof is the fuzzer.

### Added — deep native errors carry source locations (M5 polish)

- Errors raised deep in the compiler's shaping machinery — type mismatches,
  subset boundaries, `every` outside loops, `break` outside loops — now
  render with the exact source position instead of bare text. One funnel
  change covers everything: `expr`/`stmt` attach the tightest span to any
  error that does not already carry a tighter one, so user-facing errors
  point at the offending subexpression, and errors inside a function body
  point inside the body — the `in \`f\`` prefix travels with the span
  instead of destroying it.


### Added — concat, rope and the scalar conversions compile (M5)

- `concat(x, y, over: dim)` compiles byte-exact along any axis, leading or
  not — `galva-tensor` carries the matching rules for both engines.
- `rope` compiles — plain Galva in `std/nn.gva`, so every piece it touches
  came along: `sin`/`cos` tensor unary, scalar ** tensor through `pow_base`
  (the evaluator's second power rule, mirroring tensor ** scalar), and
  `int`/`float` conversions with the oracle's exact semantics — truncation
  toward zero, booleans as 0/1, trimmed text with the oracle's message.
  Attention composed with rope — the transformer pattern — compiles
  byte-exact.


### Added — the `train` construct compiles (M5, ADR 0012 native)

- `train(model, data, epochs:, optimizer:, loss:)` compiles to native code:
  trainable parameters are compile-time member paths into the layer instance
  (collection and rebinding share one vector, so order is consistent by
  construction), the batch loop is dynamic, and every step inside it is the
  machinery user code compiles to — forward through the layer, the loss
  closure, backward, the optimizer's own `step` member closure, parameters
  rebound in place through the shared stores. `examples/train-xor.gva` trains
  byte-identical to the interpreter, 400 epochs through nested library layers.
- Indexed list assignment compiles: `xs[i] = v` through any expression
  evaluating to a list — including member lists (`opt.ms[i] = …`), with the
  exact ownership discipline (the runtime clones reference values in, the
  replaced element drops exactly once).
- Closures capturing objects compile; member closure calls dispatch
  (`obj.step(args)`); object shapes extend on member write
  (`obj.newkey = v` reads back after capture); member list push
  (`obj.ms.push(v)`).

### Fixed

- Capture redirections no longer leak across function compilations — a
  structural bug any program with a closure inside a function would have
  hit, surfacing as invalid IR (`galva_rt_obj_clone` of one function
  referencing another's store).
- Object shapes captured at closure-creation time now track later member
  extensions, so writes visible after capture read correctly inside.
- `loss:` compiles as a lambda for now; a bare builtin passed as the loss is
  honestly rejected rather than miscompiled.


### Added — the standard library prelude (ADR 0014, SPEC §15)

- `use galva` bare loads the whole standard library in one line — every
  top-level module of `std/`, exactly as if each `use galva.<name>` were
  written out, in the interpreter, the native compiler and the checker alike.
- Checker diagnostic E0115 for module paths that resolve to nothing — plain
  words, the exact line underlined, where the failure used to pass silently.
  Catalogued end to end in `tests/wrong/unknown-module.gva`.

### Fixed

- Module resolution failures no longer print an empty module name
  (`there is no module `` — looked for std/.gva`) in either engine, and the
  checker no longer blesses programs both engines refuse.

### Fixed — the module seam, hardened

- The native compiler no longer overflows its stack on circular imports:
  the same plain-words error the interpreter produces, pinned by a
  non-crash test. A compiler crash on any input is a bug, says the manual.
- Module paths must begin with `galva` literally — `use delta.nn` used to
  resolve to the standard library silently, making a typo indistinguishable
  from intent. All three engines reject it in plain words (ADR 0014
  amendment, SPEC §15).
- The `tensor` constructor's contract is specified at last (SPEC §6,
  ADR 0015): positional axes — accepted by the interpreter, rejected by
  the compiler, a two-stories divergence — are now an error in both.
  Statically certain violations are checker diagnostic E0116 in the full
  format, catalogued end to end. Honestly out of scope: arithmetic on
  wrong operand types (`[1, 2] * 3`) remains a runtime error the checker
  cannot yet see — consistently in both engines, and visibly logged here
  rather than forgotten.

### Added — M5: the trainable tokenizer and `text()` compile natively

- `trainTokenizer(path, vocab:)` is in the compiled subset — byte-pair
  training deterministic and byte-exact with the oracle, glob and directory
  expansion with the oracle's newline joining inside the runtime. The
  tokenizer engine moved to its own leaf crate (`galva-tokenizer`) shared
  by both engines — one implementation, no duplication.
- `tok.encode(text)` and `tok.encodeFile(path)` return the id stream as a
  tensor on the dynamic `tokens` axis; `tok.decode(ids)` returns the text
  byte for byte; `print` of a tokenizer renders `<tokenizer of N pieces>`
  exactly like the oracle.
- `text(path)` compiles — the corpus as one character-id stream on the
  `tokens` axis, per-file deterministic vocabularies like the oracle.
- Fixed on the way: a tokenizer dropped through the list path read a
  garbage length and never returned — the scope epilogue now dispatches
  tokenizer drops correctly, pinned by a test whose clean exit is part of
  what it checks. Honestly bounded: tokenizers cannot be object members or
  list elements yet — a plain-words error says so.

### Added — M5: convolutions compile and differentiate natively

- `conv1d`/`conv2d` are in the compiled subset — forward, `stride`, and all
  three padding modes (`valid`, `same`, counts) byte-exact with the oracle.
- Gradients flow through compiled convolutions exactly like the
  interpreter's: an 80-step gradient-descent loop learning a conv kernel
  produces byte-identical output in both engines — the first M4 training
  machinery running as native code.
- The runtime computes `same` padding with the spec's asymmetric split,
  mirroring the oracle formula for formula.

### Added — M5 polish: `len` on objects and text in native compilation

- `len(obj)` returns the member count and `len(text)` counts characters,
  byte-exact with the oracle — pinned by a regression test.

### Added — M5 polish, first slice: printing and locations in native compilation

- `print` of composite values compiles byte-exact with the oracle: objects
  (nested included — the compiler hands the runtime a kind descriptor it
  cannot recover), layer instances (`<layer instance>`), closures
  (`<function>`), chains — plus the lists that already printed.
- Native compile errors now carry source locations: the subset-boundary
  dispatches (statements, expressions, module statements) point at the exact
  code instead of printing bare strings — and name the construct in plain
  words instead of dumping raw AST internals. Honestly remaining: deep
  runtime-shaping errors still surface spanless; they are the backstop, not
  the goal.
- Test harnesses pick the freshest runtime archive — a stale release build
  used to shadow the one tests just built.

### Milestone — M4 (standard library for networks and training) is done

Every word of the scope line exists, tested and documented: `Linear` and
`Embedding` library layers, norms, causal attention, RoPE, convolutions,
optimizers (Adam, AdamW — plain Galva), losses, data sources for text and
images, the trainable tokenizer, and the `train` construct itself. Honest
limitation, sequenced rather than hidden: the pieces added in this milestone
run in the reference interpreter — their native compilation is M5's work,
guarded by the byte-exact example suite.

### Added — the trainable tokenizer (ADR 0013, SPEC §6.6)

- `trainTokenizer(path, vocab:)` trains byte-pair encoding on the corpus
  itself — counting pairs and merging the most frequent, honest arithmetic
  with no hidden magic, fully deterministic. The tokenizer is a first-class
  value: `encode` compresses text to piece ids on the `tokens` axis,
  `encodeFile` encodes a whole corpus as one stream, `decode` inverts byte
  for byte. An unseen character is an error naming it, never a silent
  substitution. The M4 scope word "tokenizers" is now satisfied honestly:
  the character floor plus a trainable subword model the user owns.

### Added — the library layers Linear and Embedding

- `Linear(dimIn, dim)` and `Embedding(vocab, dim)` join `galva.nn` as
  ready-made layers in plain Galva: the weight matrix, the bias and the
  embedding table live as layer members, so `train` finds them and the
  optimizer rebinds them — no manual parameter lists. Composition is the
  documented contract: `Linear` consumes `dimIn` and produces `dim`, one
  honest `rename` at the boundary, the same line attention writes
  internally.
- `examples/train-xor.gva` rewritten on the library layers — XOR learned
  through nested `Linear` members, still pinned in CI.

### Added — positional embedding and its primitives

- `rope(x, tokens, headDim, theta = 10000)` in `galva.nn`: the rotary
  position embedding of modern transformers, written in plain Galva —
  `iota`, broadcasting, `sin`/`cos`, `narrow` and `concat`, readable end
  to end in `std/nn.gva`. Verified against hand-computed rotation angles
  in the test suite.
- `concat(x, y, over: axis)` joins two tensors along a named axis, the
  gradient slicing back along the same axis — gradcheck-verified against
  finite differences.
- `sin` and `cos` elementwise tensor operations, differentiating through
  the graph (gradcheck-verified), and scalar-base exponentiation
  `theta ** x` completing the `**` arithmetic family.

### Added — the train construct: the last slice of the M4 completion

- `train(model, data, epochs:, optimizer:, loss:)` executes — the flagship
  construct of the language, implementing ADR 0012 exactly: trainable
  parameters are the tensor members of the model instance recursively in
  declaration order, `data` is `{input, target}` sharing a leading `batch`
  axis, each step slices a batch, forwards, backwards, and the optimizer
  rebinds every member to a fresh detached leaf. No new mutation semantics
  entered the language — rebinding in scopes is all that happens.
- `AdamW` in `galva.optim` — plain Galva you can read: an object whose `step`
  closure captures it, moments lazily initialized, decoupled weight decay,
  every output detached as the manual loop's contract demands.
- `examples/train-xor.gva`: XOR learned end to end through two *nested*
  member layers — predictions exact, loss 0 — pinned in the learning tests.
- Docs EN + FR: a new *Training* page; the first-model preview notice now
  says honestly that `train` executes while `GPT`/`tokenize`/`generate`
  are still being built. ADR 0012 carries its implementation-note amendment:
  the language has no reflection, so enumeration happens in the engine and
  `step` receives the parameter list — the optimizer stays plain Galva.
- `train` runs in the interpreter today; native compilation is the M5
  follow-up, as with convolutions.


### Added — data sources, second slice of the M4 completion

- `text(path)` — a file or a glob (`"corpus/*.txt"`, sorted so every run reads
  the same stream) as character ids on the `tokens` axis, on the deterministic
  vocabulary `detokenize` shares. `images(path)` — a directory or glob of
  images stacked into `[batch, height, width, channels]`, the axis names
  SPEC §6.5 makes part of the language, normalized to 0–1. First version
  decodes PGM/PPM natively; PNG and JPEG are honestly deferred and say so in
  plain words. Following ADR 0011: a missing file, a foreign file in an image
  directory, a glob matching nothing — errors that name the path, never
  `none`, never an empty tensor pretending to be data.
- `x.batched(n)` groups n consecutive examples into a leading `batch` axis,
  the short tail dropped so no downstream shape changes silently.
  `x.shuffled(seed:)` permutes deterministically — same seed, same order.
- Docs EN + FR: a new *Data sources* page; pinned end to end in
  `galva-eval`'s test suite with real files.


### Added — convolutions, first slice of the M4 completion

- `conv1d` and `conv2d` in the interpreter, designed in ADR 0010 and specified
  in SPEC §6.4: the kernel window axes share the names of the input spatial
  axes they slide along, `over:` contracts the channel axis, the one foreign
  kernel axis becomes the output channels. Output spatial axes keep the
  input's names with computed sizes, so downstream code composes. `stride:`
  steps the window; `padding: valid` (default) or `padding: same` — a
  positional literal like an axis name — pads asymmetrically per axis so the
  output length is exactly `ceil(n / stride)`, even for even-sized and mixed
  kernels. Forward and backward are one rank-generic operation in
  `galva-tensor`, gradcheck-verified against finite differences on both the
  input and the kernel, strides and padding included.
- `examples/learn-conv.gva`: a convolution learned from data — the kernel
  starts random, `loss.backward()` flows through `conv1d`, and the loss falls
  39.5 → 0.02. Pinned in `galva-eval`'s learning tests along with
  hand-computed forward, `same`-padding and stride cases.
- Docs EN + FR: the named-axes page grows a convolutions section.
  Honest scope: convolutions run in the interpreter today — the native
  compiler subset (`galva build`) does not compile them yet, and the checker
  types their output shape as unknown rather than computing it; both are
  follow-ups the ADR already sequences.
- `padding: <count>` — symmetric zero-padding by integer positions, as
  SPEC §6.4 always said — joins `valid` and `same`. A compliance audit
  after the first push found the documents and the code telling two
  stories on padding (rule 9): the spec's `same` formula is now the one
  truth, implemented generally through asymmetric padding, and ADR 0010
  says so in its own text.


### Fixed — a false positive in the checker, found by the catalogue work

- `tensor(data, axes: [rows, cols])` was typed as a zero-axis tensor, so
  `mean(grid, over: rows)` was rejected as "no `rows` axis" on a program that
  runs perfectly — a violation of the checker's law (never a false positive).
  The checker now reads the `axes:` argument of `tensor(...)` and tracks the
  declared axes (with sizes when they are compile-time constants), so a wrong
  axis *is* caught for tensor literals — the academy's promise made true —
  and reductions over unknown shapes stay silent, matching `dot`.
  `examples/academy/11-axes-are-names.gva` was the reproducer; all Academy
  examples are now pinned in `runnable_examples_check_clean` so the hole
  cannot reopen.

### Added — the wrong-program catalogue (M2 exit, first tranche)

- `tests/wrong/`: twelve real programs that must each be rejected by
  `galva check` with exactly the diagnostic code declared in their
  `// expect E0xxx` header — E0002 unclosed text, E0011 unexpected token,
  E0012 stray semicolon, E0101 undefined name, E0110 none safety,
  E0111 unknown unit, E0112 unit mismatch, E0113 annotation violation,
  E0114 unknown type, E0201 shape disagreement, E0202 missing reduction
  axis, E0203 duplicate axis name. The suite runs the real CLI end to end
  (`galva-cli/tests/wrong_programs.rs`) and refuses extra diagnostics, so
  each entry pins one error, not noise.
- Every code above now has its own section in the error-messages docs,
  English and French, quoting the diagnostic the compiler actually prints.
- Second tranche: E0001 unexpected character, E0003 unclosed comment,
  E0004 C operators out of habit, E0010 misplaced `export`/annotation,
  the broadcast variant of E0201, the return-position variant of E0113,
  the comparison variant of E0110, and E0300 division by zero at run time
  — every diagnostic code a user can meet is now pinned end to end.
- SPEC §16's diagnostic example was aligned with reality: it now quotes
  the E0110 diagnostic the compiler actually prints instead of an
  invented E0412 — one story, per the fidelity rule.

### Added — the Galva Academy

- The Galva Academy: a complete learning path in the docs, from the first
  `print` to inventing architectures — five parts, twenty-seven lessons, in
  English and French. Every lesson dissects real runnable programs
  (`examples/academy/`, covered by workspace tests): the one-dial machine that
  finds the truth alone, XOR's committee, the standard library's attention.
  Landing navigation and footer link to it.


### Changed — website identity

- New identity: ink background, paper-white type, a single "volt" accent
  (#d4ff3f); Geist, Geist Mono and Instrument Serif (fonts pinned to releases
  older than seven days). New mark: a geometric G drawn as a galvanometer — the
  crossbar is the needle, the volt node its pivot. A detailed "instrument"
  version with dial ticks for large sizes, a plain one for 16–40 px, light
  and dark variants, favicon and wordmark.
- Landing rebuilt: galvanometer motif, product shot of the real
  `causalAttention` from `std/nn.gva` beside a real terminal session, a proof
  strip limited to measured facts, verbatim `galva check` diagnostics (shapes,
  units, absent values) in CSS-only tabs, the interpreter/LLVM parity diagram,
  domain and roadmap status stated honestly. No client script except copy.
- Documentation rebuilt on the same identity: custom header brand, segmented
  theme and language switches instead of native selects (dark by default),
  restyled Pagefind search (pill trigger with key caps, centered dialog,
  volt highlights, an empty state with suggested pages and keyboard hints),
  sidebar, table of contents, tables, asides, pagination. The landing hero
  fills the first screen, with a scroll cue to the product shot.
- Hero motion: a canvas network learns (signals propagate, weights converge,
  a loss curve falls), then its active output generates text, an image
  denoising out of noise, a waveform and a video in turn. No dependency,
  paused off-screen, a single still frame under `prefers-reduced-motion`.
- Galva syntax highlighting in the docs: a TextMate grammar shared with the
  VS Code extension (`editors/vscode/syntaxes/galva.tmLanguage.json`) and a
  matching `galva-ink` code theme; the 32 `galva` code blocks were plain text.

### Changed

- `galva check` accepts directories and several paths; `galva build` runs the
  static checker first, so a program with errors never reaches the backend.
- Diagnostic codes de-duplicated: lexer and parser errors now use E0001–E0012,
  leaving E01xx for the checker. Backend failures report E0301.
- `galva-types` is split into `checker`, `types` and `units` modules (no
  behaviour change). Lambda, layer, run and kernel parameter annotations are
  validated like function parameters.

### Added — checked type annotations (ADR 0009, SPEC §5.1)

- Annotations on parameters, returns and constants are verified — they were
  parsed and silently ignored. `fn decay(dt: ms)` called with `5mV` is error
  **E0113** at the call site, with both the annotation and the mismatching
  value labeled; a `return` that breaks its contract is caught at the return.
  Writing a type that does not exist is error **E0114**.
- Annotated parameters bind their contract inside the body, so library code
  is checked even before anyone calls it. `fn f(x: text?)` closes the last
  `none` hole: the parameter must be narrowed inside the body (ADR 0007), and
  passing `none` to a non-optional parameter is an error. Units and tensor
  axis names cross annotated boundaries the same way — `[tokens, dim]`
  matches by name, sizes free unless pinned (`[dim: 64]`).
- Scope, honestly: integer annotations reject floats, float annotations
  accept integer literals; dtypes are parsed but unchecked (no dtype tracking
  exists yet); object types are not writable in type position yet.
  Annotations are compile-time only — neither engine re-checks at run time.
- A pre-existing hole closed in the doing: `const` declarations were never
  checked nor even defined in the checker's scope.
- Docs: E0113/E0114 section on the error-messages page, EN and FR. Snapshot
  tests pin the rendered diagnostics.

### Added — units of measure in `galva check` (ADR 0008, SPEC §11.1)

- Numbers with physical units — `20ms`, `-65mV`, `16kHz`, `5Nm` — are checked
  statically. `20ms + 5mV` is error **E0112** ("you cannot add time and
  voltage"), with both operands labeled and a fix proposed. A bare number has
  no dimension: `tau + 5` is an error too. Multiplication and division
  compose freely (`5mV / 20ms` is a `V/s`); a quantity divided down to
  dimensionless is a plain number again. Unknown suffixes (`5xyz`, a prefix
  alone like `5M`) are error **E0111**.
- Unit strings parse multiplicatively and case-sensitively: `mV` is
  millivolt, `Nm` newton·meter, `s` the second and `S` the siemens; `kg` is
  atomic. Dimensions flow through variables, branches and user function
  calls. When a unit is not knowable, the checker stays silent — never a
  false positive.
- Scope: checking only, honestly. Programs using units still do not run;
  the runtime representation arrives with the brain-inspired runtime (M9).
- Docs: E0111/E0112 section on the error-messages page, EN and FR. The
  rendered diagnostic is snapshot-tested.

### Fixed — single-expression function bodies were never checked

- `fn f(x) = expr` bodies were invisible to the checker: neither the
  top-level pass nor call-site instantiation looked inside them. A shape or
  unit mistake inside a single-expression function is now caught at the call
  that causes it, and the inferred return type feeds back into inference.

### Added — `none` safety in `galva check` (ADR 0007, SPEC §4.1)

- The checker infers optional types from the program's flow. Using a value
  that may be `none` is error **E0110**. The message points at the use, shows
  where the `none` comes from, says why and proposes a fix (`!= none` or
  `??`). The checker follows `if`/`else if`/`else`, loops (which may run zero
  times), `break`/`continue`/`return`, `and`/`or`/`not` and `??`.
- Assignment in the checker now reassigns the nearest binding (SPEC §4). A
  write inside a branch used to create an invisible inner binding, so the
  checker forgot what happened after the branch.
- Documented limit: optional types do not cross function calls yet. A
  parameter that receives `none` is not checked inside the body.
- Every runnable example and the standard library still check clean. The
  rendered diagnostic is snapshot-tested. Docs: E0110 section on the
  error-messages page, in English and French.

### Fixed — `x == none` / `x != none` on every value

- The interpreter rejected `tensor != none` ("cannot mix tensors with none")
  even though the spec requires exactly that check. A comparison with `none`
  now tests presence for every value in both engines, and parity tests cover
  tensors, lists, objects and text. This resolves the divergence recorded in
  the M5 notes.

### Fixed — French typography in the docs

- Non-breaking spaces before `: ; ! ?` and inside « » in every French docs
  page, as AGENTS.md §8 requires.

### Added — `none` inside objects in the compiled backend

- `{ width: 784, dropout: none }` compiles byte-exact — optional config
  members, the real ML pattern. Literal `none` is a compile-time definite
  value: it stores as a scalar zero word, the member type table keys it as
  `NoneTy`, and reads need no runtime call at all. Sometimes-none (holey)
  members stay honestly out — their type is genuinely undecided.

### Added — lists of layer instances in the compiled backend

- `[head1, head2]` compiles byte-exact — construction, indexing, iteration
  with invocation and member access. `LayerType` already carries its type
  index in the scalar type, so the generic homogeneous-list machinery
  accepts it with one `list_of` arm; iteration drops each element through
  object machinery. Two real leaks found and fixed in the doing: the
  iteration drop-previous missed layer types (15 MB over 20,000 iterations,
  now flat at 2.3 MB), and the overwrite-drop of reassignment fell through
  to the wrong runtime path.

### Added — lists of objects in the compiled backend

- `[cfg1, cfg2]` compiles byte-exact — construction, indexing, `push`,
  iteration and member reads through list elements. The element shape is
  compile-time information the scalar type cannot carry, so
  `ListObject(shape)` records it in the list type itself and element reads
  recover it exactly — the same guided-typing discipline as chains. The
  runtime already cloned tag-4 handles symmetrically on push and read, so
  ownership needed no runtime change: memory flat at 2 MB over 20,000
  iterations of build-index-iterate. Homogeneity is enforced per shape —
  a list of objects holds one shape, mismatches are compile-time errors.

### Added — tensor negation in the compiled backend

- `-x` on tensors compiles byte-exact through the shared unary-op
  machinery — no more `0 - x` workaround.

### Added — objects as layer members in the compiled backend

- `cfg = { width: dim, depth: 2 }` in member position compiles — config
  objects construct, read inside `run` and read externally byte-exact.
  Object shapes are compile-time information the scalar type cannot carry,
  so the constructor registers each object member's shape and reads recover
  it exactly. Memory flat at 2 MB over 20,000 constructions.

### Added — `every N steps` in both engines (ADR 0006)

- The training-loop cadence sugar is exactly defined and implemented:
  every loop carries an implicit iteration counter starting at 0, and
  `every N steps { body }` is precisely `if counter % N == 0 { body }` —
  the body fires on the first iteration and every N after, scoped to the
  nearest enclosing loop. Outside any loop the compiled backend rejects it
  at compile time; the oracle reports it at runtime. Byte-exact in `for`
  range loops, list loops, `while` loops and nested loops.

### Fixed — compound assignment silently dropped its operator

- `x += 1` compiled as `x = 1` in the native backend — the compound
  operator was parsed but never read, a silent divergence on core control
  flow. Found by systematic probing. The compiled backend now desugars
  exactly like the oracle (`x += v` is `x = x + v` through the same binary
  machinery); all four operators byte-exact in loops, with `break`, on
  floats, with regression tests.

### Added — data builtins compile; learn-mnist trains natively, byte-exact

- `idxImages`, `idxLabels` and `accuracy` compile — the IDX parsing mirrors
  the oracle down to the magic bytes, and accuracy's argmax-over-the-class-
  axis logic is the same loop in both engines.
- `examples/learn-mnist.gva` — a real two-layer network trained end to end
  on 60000 handwritten digits — **compiles to a native binary and trains
  byte-exact**: same loss at every logged step, same final accuracy, digit
  for digit. The compiled backend now trains real machine-learning programs.

### Added — closures cross every boundary in the compiled backend

- Passing closures as arguments, capturing loop variables fresh per
  iteration, and — the classic test — a closure escaping its creating
  frame all compile byte-exact. The escape case works because captures
  live in the reference-counted store, never in the dead frame: `counter`
  returns `step => n + step`, the frame dies, and `c(1)` still reads `n`
  correctly at `101` then `102`.

### Added — tensor method reductions in the compiled backend

- `x.sum(over: n)` and `x.mean(over: n)` — the method forms of the
  reductions — compile byte-exact, routing to the same runtime ops as the
  free forms.

### Added — closures in the compiled backend (ADR 0005)

- `double = x => x * 2` compiles with the spec's exact semantics: **capture
  by reference**. Capture analysis is compile-time and syntactic; captured
  variables move into one shared object store at creation, and every read
  and write afterwards — inside the closure and outside alike — goes
  through that store. Reassignment after creation is visible inside the
  closure (`11` then `21`, byte-exact), never a snapshot.
- The body compiles once per capture signature with the store as the hidden
  first word — the run-dispatch design of layers, generalized, exactly as
  ADR 0005 decided. Escaping frames are correct by construction because
  captures live in the reference-counted store, not in allocas.
- Scalar and tensor captures verified byte-exact; memory flat at 2.2 MB
  over 20,000 closure creations and calls.

### Added — repeat chains in the compiled backend

- `blocks = repeat n as i { Attention(…) Experts(…) }` in member position
  compiles: one runtime loop pushes each instantiation into the chain list,
  and the compile-time chain type — the fixed sequence of line layer types —
  makes invocation dispatch fully static. `blocks(x)` flows the input through
  every line of every block with exact ownership: each element read is a
  clone, each flowing value consumed exactly once per line.
- The pipe operator flows through layer instances and chains, not just plain
  functions — `tokens -> embed -> blocks -> norm -> output`, the exact
  gpt-oss pattern, compiles byte-exact. Memory flat at 2 MB over 20,000
  chain constructions and invocations.
- Heterogeneous chains (different layer types per line) dispatch statically
  by construction; the flowing type must stay uniform line to line, a
  compile error in clear words otherwise.

### Added — training through layers, byte-exact end to end

- Member-path assignment `mlp.up.w = mlp.up.w.descend(lr)` in both engines:
  the oracle gained layer member writes (objects already had them), the
  compiled backend writes through the same obj_set store discipline. A full
  XOR training loop — forward through composed layers, backward, descend —
  compiles byte-exact, loss 1.9181 → 0.1557 identical, memory flat at
  2.5 MB over 3000 steps (descend detaches, the spec's contract holds).
- Writing an unknown member is a compile error in the native backend where
  the oracle reports it at runtime — the same semantic surface.

### Added — examples build byte-exact in CI

- `crates/galva-cli/tests/examples.rs` runs all six compilable examples
  through both engines and compares output byte-exact — the regression
  net AGENTS.md §6 always required, in place after the shadowing bug
  proved the gap.

### Fixed — user functions shadow builtins in the compiled backend

- A program (or the std) defining `weights` lost to the builtin constructor
  at every call site — the exact oracle rule the interpreter already
  enforces. mlp-std stopped compiling the day the `weights` constructor
  landed; it compiles byte-exact again, and the regression test keeps it
  that way.

### Added — layers in the compiled backend (ADR 0004)

- **Layer declarations, instantiation, `run` dispatch and member access
  compile byte-exact** — `lin = Linear(4, 3, seed: 1)` builds through a
  constructor specialization, `lin(x)` dispatches to `run` with the instance
  as the borrowed hidden first word, `lin.w` and `lin.dimIn` read members
  and parameters uniformly, exactly the oracle's construction environment.
- **Assignment to a member inside `run` writes the store** — `w = w + x`
  persists across calls byte-exact, the ownership discipline exact: the
  store clones on write, the original drops right after, replacement drops
  the previous value once. Memory ownership validated flat on read-only,
  write-only and arithmetic loops; self-referencing accumulation
  (`w = w + x`) grows exactly like the interpreter — the autodiff graph's
  correct semantics, not a leak, and the compiled program uses 3x less
  memory than the oracle on the same workload.
- Instances reuse the object runtime store with a new member tag for object
  handles, so nested layer composition has correct recursive ownership.
  Member-position `repeat` chains remain honestly rejected (ADR 0004).

### Added — the weights constructor in the compiled backend

- **`weights(shape, seed: …)` compiles** — scaled-normal trainable
  initialization, bit-exact with the oracle (scale sqrt(2/(fan-in +
  fan-out)), first axis fan-in, last fan-out). Reading the constructor for
  this slice exposed a real divergence: the compiled `randn` defaulted to
  seed 0 where the oracle uses 42 — fixed in both, verified byte-exact on
  seedless calls.

### Added — printing lists in the compiled subset

- **`print` handles whole lists** in the oracle's exact `[a, b]` format —
  ints, floats (including the `-0` correction), bools, strings, tensors
  inline, and depth-two nesting. The element kind travels as compile-time
  knowledge, nested kinds encoded as 10 + inner kind so the printer
  recurses. Byte-exact probe, parity test in the suite.

### Added — nested lists in the compiled subset

- **Lists of lists compile** — `[[1, 2], [3, 4, 5]]`, pushing typed lists,
  extraction at both depths, byte-exact with the oracle. The runtime lists
  became self-describing: the element tag is adopted from the first push
  and drops recurse with no compile-time help, so ownership is automatic at
  every level. Memory stress: 30,000 iterations building shared nested
  lists peak at 2 MiB — no leak, no double-free. Depth 3+ and lists of
  objects are honestly rejected, as the compiled subset's documented
  boundary.

### Added — tensor comparisons in the compiled backend

- **Both engines now produce mask tensors for element-wise comparisons** —
  the native runtime exposes the six comparison kernels through the same
  shared ops module, so parity comes by construction: probe byte-exact,
  including cross-axis broadcasting and mask multiplication. The
  stale-archive trap is documented in AGENTS.md: the runtime static library
  is not a cargo dependency of the CLI, rebuild it explicitly after touching
  galva-runtime-native.

### Added — tensor comparisons in the reference interpreter

- **Element-wise comparisons produce mask tensors** — 1.0 where true, 0.0
  where false, axes aligned by name with broadcasting like every element-wise
  operation. SPEC §6.2 now carries the convention: masks combine and select
  with multiplication, NaN compares false everywhere, and no gradient flows
  through a comparison — it is a choice, like argmax, and backward walks
  through masked computations keep working.
- Oracle golden tests cover scalar broadcast, tensor-tensor, cross-axis
  broadcasting and the gradient contract.

### Added — repeat chains in member position + the weights builtin (oracle)

- **`repeat n as i { … }` in member position builds the chain** — the
  gpt-oss pattern works end to end in the interpreter: each iteration
  evaluates its bare layer lines with `i` bound, and the chain applies every
  block in order, each block applying its lines in order. `x -> blocks`
  pipes through the whole stack; a chain of zero blocks is the identity.
  `repeat` outside a layer stays the plain loop.
- **`weights(shape, seed: …)` is a builtin** — trainable tensors in layers.
  Initialization is the standard library's rule generalized to any shape:
  scaled normal, scale sqrt(2 / (fan-in + fan-out)). EXPERIMENTAL — the
  init policy firms up with real model training.
- 15/15 oracle layer tests, including the hand-computed alternation proof.
- **A user binding shadows a builtin of the same name** — written into SPEC §7.
  The builtin `weights` revealed the conflict with the standard library's own
  `weights` function; progressive power means library code is plain Galva the
  user can replace, so scope wins over builtins uniformly. mlp-std remains
  byte-identical in both engines.

### Added — layers in the reference interpreter (ADR 0003)

- **`layer` constructs and runs in the oracle** — the semantics of SPEC §9
  made precise in ADR 0003: the declaration is a value capturing its
  definition environment; instantiation binds parameters with the
  function-call rules then evaluates member declarations in order, each
  visible to the next; calling the instance evaluates `run` with members and
  parameters in scope by name. Nesting composes for free.
- Member access reads members and parameters uniformly; a layer without
  `run` cannot be called; unknown members, missing arguments and `repeat`
  in member position are clear errors, never silent misreads.
- 10 golden oracle tests in `crates/galva-eval/tests/layers.rs` — the
  contract every backend will be measured against.

### Fixed — diagnostics no longer panic on errors raised inside modules

An error thrown inside an imported module (like `std/nn.gva`) carries spans
into the module's own text; rendering them against the importing file
sliced out of bounds and panicked — a compiler crash on user input. The
renderer now degrades honestly: the plain message plus a note that the
error was raised inside an imported module. Precise module locations are
follow-up work.

### Added — M5 slice 13: object literals — `{ vocab: 100 }` compiles

- **Object literals compile** with the oracle's exact semantics: entries
  evaluate in written order, `{ key }` shorthand reads the variable, a
  duplicate key keeps its first position and takes the last value. Shapes
  (ordered key/type layouts) are registered at compile time, so member
  access stays statically typed.
- The runtime object store grew up: entries carry an auxiliary tag and the
  clone-on-write / drop-on-death discipline now covers every reference type
  — tensors, lists (recursively, with their element tag) and strings — where
  only tensors were handled before. Replacing a key drops the previous
  reference value exactly once.
- Memory-clean under stress: 30 000 rounds building objects holding a
  tensor, a string and a list peak at 2.6 MiB.
- Nested objects and objects crossing function boundaries remain outside
  the compiled subset, as clear compile errors.
- 64/64 parity tests.

### Added — M5 slice 12: named arguments — mlp-std trains natively, byte-exact

- **Named arguments compile for user functions** — the oracle's binding
  (positional fill in order, named fill by parameter name, defaults for the
  rest) is resolved at compile time into a per-parameter specialization key:
  supplied arguments are marshalled in declaration order, defaulted
  parameters compile their defaults inside the callee, where a default may
  use any parameter before it. `scale(by: 4, x: 5)` binds exactly like the
  interpreter; unknown names, duplicates and missing arguments are compile
  errors.
- **`examples/mlp-std.gva` compiles end to end** — XOR trained through the
  standard library (`weights`, `linear`, `relu`, `crossEntropy`, `adam`)
  natively: loss 1.9181 → 0.0001, byte-identical to the interpreter.
- 63/63 parity tests.

### Added — M5 slice 11: destructuring reassignment — learn-linear trains natively, byte-exact

- **`w, b = updated` compiles with the oracle's exact rule** — destructuring
  writes the nearest existing binding or declares fresh; reassigning a
  runtime-object binding drops its previous handle. The optimizer-loop
  pattern (`w, m, v = adam(…)` per parameter, then written back) now works.
- **`examples/learn-linear.gva` compiles end to end** — linear regression
  through the standard library (`galva.nn`, `galva.optim`) recovers
  y = 2x + 1 natively: loss 0.4891 → 0.0000, w → 2, b → 1, byte-identical
  to the interpreter.
- 62/62 parity tests.

### Added — M5 slice 10: learn-xor compiles and trains natively, byte-exact

- **`w.descend(lr)` compiles** — one gradient-descent step as a fresh leaf,
  the oracle's exact rule. The runtime primitive zips `w − lr·g` in data
  order; the method wiring uncovered and fixed a double-free pattern (arms
  must not drop the receiver — the shared epilogue owns it).
- **`examples/learn-xor.gva` compiles end to end** — the classic proof of
  learning runs natively: 2000 steps, loss 2.1022 → 0.0015, every output
  byte identical to the interpreter. The pieces were already there (nested
  tensor literals, `relu`/`dot`/`crossEntropy`, backward, holey `none`) —
  `descend` was the last missing one.
- Also in this slice: single-expression function bodies, lists of strings
  with iteration/indexing/destructuring, text concatenation.
- 60/60 parity tests.

### Added — M5 slice 9: the compiled catch-up begins — break/continue, repeat, const, none

- **Loop control flow compiles** — `break`/`continue` in `while`, `for` and
  `repeat` loops, with the ownership invariant the compiler already assumed:
  exiting a loop early drops every scope-created tensor, string, list or
  object down to the loop body. Memory-stable under 100k-iteration tensor
  stress (2.9 MiB peak where a leak would mean gigabytes).
- **`repeat n as i { … }` compiles** as a counted loop with break support.
- **`const` declarations compile** as checked first assignments.
- **`none` compiles** — the literal, holey variables (`lossBefore = none`
  filled inside a training loop — the learn-xor pattern, byte-exact),
  `x == none` / `x != none` null checks and the `??` fallback with exact
  short-circuit semantics (the right side never evaluates when the left is
  present). Documented subset restrictions: a holey variable resolves to one
  runtime-object type at its first value assignment; `??` needs that
  resolution to have happened in program order. Documented divergence: the
  interpreter rejects `tensor != none` at runtime where the spec mandates
  absence checks — the compiled subset follows the spec until optional types
  reconcile the oracle.
- 55/55 parity tests, ownership verified byte-exact and memory-flat.

### Added — M5 slice 8: the fusion campaign — 2.1× faster training, bit-exact

- **Vectorized contraction kernel** — the measured whale (46.5% of wall time
  by the new op census). The rank-1-update inner loop now vectorizes through
  the slice-zip form; accumulation order per output element is unchanged, so
  results are bit-for-bit identical. 2.1× end-to-end on tiny-gpt, for the
  interpreter and compiled programs alike (shared kernels, honest framing).
- **Zero-copy identity arrange** — arranging to the axes a tensor already
  has returns the tensor itself: no copy, no graph node. Halved arrange
  traffic (3.1 G → 1.5 G elements).
- **Contraction output moves instead of copying** when the canonical layout
  already is the output order — another ~940 M copied elements gone per run.
- **Fused backward kernels** — unary elementwise ops, same-shape division
  and softmax compute gradients in a single pass with a single allocation,
  replacing compositions that materialized up to five intermediates; per
  element the exact same arithmetic in the exact same order — bit-exact.
- **Nodeless backward** — gradient arithmetic no longer allocates autodiff
  graph nodes it can never use (backward is first-order).
- **`GALVA_TENSOR_CENSUS=1`** — op counts, output-element traffic and per-op
  time share printed at exit, for the interpreter and compiled programs
  alike; zero cost when off. The standing profiler, since perf/ptrace are
  locked down on the dev machine.
- tiny-gpt end-to-end: native 46.8 s → **21.5 s** (18 MiB), interpreter
  47.4 s → **22.2 s** — output diff-verified identical at every stage.
  Methodology lessons and negative results (target-cpu=native: no gain;
  cross-build layout noise is ±15% and runtime-switchable A/B is now the
  required protocol) are in benches/README.md.


### Added — M5 slice 7: tiny-gpt compiles and trains natively, byte-exact

- **The M5 exit criterion is met.** `examples/tiny-gpt.gva` compiles to a
  native executable: 2000 adam steps of the full multi-head transformer —
  charTokens corpus loading, embedding gathers, causal attention, the
  optimizer's list destructuring — loss 2.6276 → 2.0248, then text
  generation. Output is **byte-identical** to the interpreter, verified by
  diff: same losses at every step, same generated characters.
- **Objects in compiled programs** — reference-counted, heterogeneous with
  per-element type tags; compile-time shapes in a registry so `corpus.vocab`
  and `corpus.tokens` type-check statically. Member access unifies tensor
  members and object keys behind one dispatch.
- **The corpus builtins** — `charTokens(path)` and `detokenize(ids, path)`
  in the native runtime, same deterministic sorted-character vocabulary as
  the interpreter.
- **Tensor interpolation** — `"loss {loss}"` renders tensors exactly the
  way print does.
- **`tensor(list, axes:)`** — tensor construction from a list variable,
  the generation loop's window construction.
- **Loop-variable scoping matches the interpreter** — the variable dies
  with the loop, so repeated `for p in …` loops compile; a real divergence
  found by tiny-gpt itself.
- 45/45 parity tests byte-exact.


### Added — M5 slice 6: strings compile

- **Strings in compiled programs** — literals, printing, interpolation
  (`"step {step}  loss {loss}"`) with int/float/bool/string parts rendered
  exactly the way print renders them. Immutable reference-counted handles
  with the same ownership discipline as tensors and lists: cloned on load,
  dropped exactly once, concatenation intermediates dropped as they fold.


### Added — M5 slice 5: lists compile

- **Lists in compiled programs** — the optimizer loop's: empty
  creation (`xs = []`, element type learned at the first push), literals,
  `push` mutation through the reference, `len`, indexing, iteration
  (`for p in xs`), destructuring (`wNext, mNext, vNext = adam(...)`) and
  list-returning functions. Tensor elements follow the ownership discipline:
  cloned in, cloned out, dropped exactly once — 2000 iterations of
  push-and-reset stay flat in memory. Reassigning `xs = []` adopts the
  variable's existing element type instead of clashing with it. Homogeneous
  element types, encoded in the scalar type system so function specialization
  keys stay simple; lists of lists rejected with a clear compile error.


### Removed

- The GitHub Actions workflow. It ran on every push but could never pass as
  written — the workspace now requires LLVM 18, which the runners do not
  provide — and Moussa does not build with GitHub Actions. Verification is
  the local suite of AGENTS.md §10, which is complete; CI returns when the
  project wants it, with the LLVM setup it needs.


### Added — M5 slice 2: tensors in compiled programs

- **`dot` contractions and `sum`/`mean` reductions compile** — `over:` axis
  positions passed as compile-time literals, never evaluated, per SPEC §6.1.
  `dot(a, w, over: [dimIn])` and multi-axis reductions are bit-identical to
  the interpreter.

- **`galva build` compiles tensor programs.** `zeros`/`ones`/`randn`/`full`
  constructors with named axes, tensor arithmetic (`+ - * /`) with automatic
  scalar wrapping, `print` byte-identical to the interpreter, tensors flowing
  through variables, copies, loops and branches. Compiled executables are
  self-contained: the tensor runtime (`galva-runtime-native`, a C ABI over
  `galva-tensor`) is statically linked in.
- **Correct memory management by construction.** Every tensor handle is owned
  and dropped exactly once — loads clone, operations borrow, reassignment
  drops the overwritten handle, scope exits and every return path drop the
  rest. Proven by `tensor_loop_memory_discipline`: 2000 iterations of
  `x = x * 1.0001` on a 100-float tensor in 5.9 MB total (the interpreter
  takes 49.6 MB on the same program) with bit-identical output.
- Parity suite: 22 tests compile, link, execute and compare, including the
  reproducibility promise — `randn(seed: 7)` gives the same values compiled
  and interpreted, byte for byte.
- Fixed en route: first tensor assignments dropped the slot's uninitialized
  content (the drop-on-reassignment logic ran before the first store) —
  caught by gdb as a drop of a stack address, fixed structurally, covered by
  the tests now.

### Added

- **`galva build` — the first native compilation slice (M5).** Programs in the
  static scalar subset compile through LLVM to real native executables:
  integers, floats, booleans as a strict type of their own, arithmetic,
  comparisons, lazy `and`/`or`, `if`/`else` chains, `for` loops over ranges,
  user functions with integer parameters (recursion included), `print`.
  Anything outside the subset is a compile-time error in plain words — never
  a guess, never a silent semantic drift. 14 parity tests pin the compiled
  output against hand-computed oracles, including division/modulo sign
  semantics and the interpreter's strict truthiness rule ("Galva does not
  guess truthiness" — `if 5` is rejected by the compiler exactly as by the
  interpreter). Invalid IR is rejected at compile time by LLVM's verifier.
  LLVM 18 via `inkwell` 0.5, dynamically linked against the system library.
- Benchmark `benches/fib32.gva` — the first native-vs-interpreter measurement.


### Fixed

- Parser: error recovery in parameter lists could spin forever without consuming
  input on malformed code (`fn 42 }`), growing memory until the machine stalled.
  Found by the new fuzzer; every parsing loop now makes progress or exits.
- Parser: degenerate tokens from unterminated interpolated text panicked the
  span arithmetic. Found by the fuzzer as well.

### Performance — tensor kernels: 72 s → 4.4 s (16.4×) on the standing workload

Measured with `benches/kernel-times.sh` (200 training steps + 20 generation
steps of tiny-gpt, wall clock, `--release`, dev machine — method and history in
`benches/README.md`), each step verified by the full test suite including every
finite-difference gradcheck:

- Binary ops: same-shape and scalar fast paths plus an incremental coordinate
  walk — the inner loop no longer does an integer division, a modulo and a
  string lookup per axis per element (72 s → 56 s).
- Contraction rewritten as batched contiguous matmul: both operands rearranged
  once into canonical form, then rank-1-update loops the compiler can vectorize
  (56 s → 19.6 s).
- `arrange` same medicine — it is everywhere in backward (19.6 s → 6.96 s).
- `reduce` same medicine (6.96 s → 4.37 s).

No semantics changed: the autodiff graph, the op set and every numerical result
are identical — only the index arithmetic changed.

### Added — M5 begins: pipeline decision and the opening measurement

- ADR 0002 fixes the native-compiler pipeline: minimal tensor IR → optimization
  passes → LLVM through inkwell on the system LLVM 18, whole-program compilation
  of the static subset, the interpreter as permanent oracle.
- `GALVA_PROFILE=1` — a coarse profiler measuring where interpreter time goes.
  The opening measurement it enabled (tiny-gpt): backward 75% of runtime, forward
  kernels 18%, dispatch only 8%. The compiler's value is fusion and memory
  planning, not removing interpretation — the measurement is in the ADR appendix.

### Added — losses and multi-axis reductions (M4)

- `std/nn.gva` grows `mseLoss` — mean squared error for regression, written in
  plain Galva. `examples/learn-linear.gva` is the simplest proof that Galva
  learns: linear regression recovers y = 2x + 1 exactly (w: 2, b: 1.0000001).
- Reductions now remove several axes, as SPEC §6.2 always said:
  `mean(x, over: [batch, dim])`. The engine supported it; the binding did not.
  Regression coverage includes the backward rule end to end (the regression
  converging is the proof).

### Added — the transformer moves into the library (M4)

- `std/nn.gva` grows `rmsNorm`, `causalAttention` and `feedForward` — the real
  transformer blocks, in plain Galva. `examples/tiny-gpt.gva` is rewritten on
  the library: attention, normalization and Adam come from `std/`, the file
  keeps only the architecture, the data and the training loop. Same seeds,
  same loss trajectory — the refactor preserves exact semantics.
- There is deliberately no `embed` wrapper: `gather(table, ids, over: vocab)`
  already says everything and the axis name is the caller's meaning.

### Fixed — checker and module semantics

- Axis positions in the checker refined to match the interpreter exactly:
  `rename`/`split`/`merge` positional arguments are pure axis names, while
  `into:` entries and `causalMask` arguments are real expressions — they draw
  sizes from same-named variables. Module isolation means library functions
  receive the sizes they need as explicit parameters (`causalAttention` takes
  the head geometry and context length); documented in `std/nn.gva`.
- Checker tests now resolve modules against real paths, like the CLI —
  examples using `use galva.nn` check clean in CI.

### Added — the standard library begins (M4)

- `std/nn.gva` — `linear`, weight initializers — and `std/optim.gva` — Adam written
  in plain Galva, state and all. `examples/mlp-std.gva` trains XOR through them
  (loss 1.92 → 0.0001), the first program built on the library.
- SPEC §10 documents the manual training loop as implemented: `backward`, `grad`,
  `descend`, `detach`, `zerosLike`, `item` — including why `detach` is load-bearing.
- Regression coverage: `over:` axis names in method calls, detach semantics, and an
  end-to-end run of the std-library example.

### Fixed — interpreter semantics

- Axis names after `over:` in **method** calls (`x.dot(w, over: [dimIn])`) were
  evaluated as ordinary variables — undefined-name errors for correct programs.
  Method calls now desugar to the same syntax-aware path as function calls.
- `std/optim.gva`'s Adam now detaches its outputs: optimizer arithmetic is tensor
  arithmetic, and an undetached update chains the autodiff graph through every
  step — memory grows linearly and backward re-walks the whole history, making
  training quadratic in the number of steps (800 steps: 69 s → 0.08 s, memory flat).

### Added — correctness tooling

- Parser fuzzer (`crates/galva-syntax/tests/fuzz.rs`): thousands of token soups,
  random bytes and mutated valid programs per run — the parser must never panic
  nor hang. Required by M1's exit criteria, now truly met.

### Added — tensors and autodiff (first slice of M3)

- `galva-tensor`: named-axis tensors on CPU — broadcasting aligns by axis **name**,
  never by position. Contraction `dot(a, b, over: dim)`, reductions `sum`/`mean`,
  `softmax`, `crossEntropy` with class indices, elementwise `relu/exp/log/sqrt/tanh/sigmoid`.
- Reverse-mode autodiff: `loss.backward()` writes `.grad` on every tensor of the graph,
  and `w = w.descend(lr)` performs a gradient step as a fresh leaf.
- Every backward rule is verified against finite differences (10 gradient checks,
  including a full matmul → relu → matmul → cross-entropy MLP).
- The interpreter now speaks tensors: `zeros`/`ones`/`randn` constructors with shapes
  written as `[batch, dim]` — axes take the variables' names, per rule 1 — tensor
  arithmetic with `+ - * / **` mixing scalars freely, and the training builtins above.
- `examples/learn-xor.gva`: a small network learns XOR end to end, in plain Galva
  (loss 2.10 → 0.002). A CI test replays it and asserts the loss drops.
- `narrow` slicing along a named axis (with its backward rule) — how training loops
  carve batches out of a dataset.
- IDX dataset loaders `idxImages`/`idxLabels` and a stopgap `accuracy` builtin.
- `examples/learn-mnist.gva` + `scripts/download-mnist.sh`: a two-layer network trains
  on the real MNIST dataset. Accuracy is measured on the full 10000-digit test set
  and documented only with the exact command and hardware used.


### Added

- `galva run` — the reference interpreter executes the scalar subset of the language:
  numbers, text, booleans, lists, objects, functions, closures, pipes, destructuring
  and control flow, with human-readable runtime errors. Domain constructs (`layer`,
  `kernel`, units, …) fail with honest "not yet" messages.
- `galva fmt` — layout normalization driven by lexer tokens: two-space indentation,
  trailing whitespace and blank runs, exact final newline. v1 does not rewrite expressions.
- Examples `fizzbuzz.gva` and `fibonacci.gva`, which run today.
- The website: landing page and documentation in English and French (Astro + Starlight),
  machine-readable status at `/status.json`.
- `galva check` — parses a file and reports every problem, rendered in the style of
  SPEC §16 with colors, underlines and fixes.
- The compiler front end: `galva-diagnostics` (spans, codes, rendering) and
  `galva-syntax` (lexer and parser for the full grammar, with error recovery).
- Examples covering the design: `hello`, `gpt-oss`, `train-loop`, `neurons`,
  `agent-arm`, `kernel-norm`, `vision`, `fine-tune` — all enforced to parse by tests.
- Language specification draft v0.1 (`SPEC.md`).
- Project operating manual for contributors and coding agents (`AGENTS.md`).
- Roadmap with milestones M0–M11 (`ROADMAP.md`).
- Repository infrastructure: pinned toolchain, `cargo deny`, dual license, CI running
  fmt, clippy, tests, deny and the website build.

### Added

- **Tensor operations for transformers**: `gather` (embedding lookup, with scatter-add backward), `split` (unmerge an axis into several), `argmax`, `iota`, `causalMask`, `detach`, `zerosLike`, `rename`/`flat` bindings, multi-axis contraction `dot(over: [heads, headDim])`, `.item()` for scalar extraction, `charTokens`/`detokenize` corpus builtins.
- **Duplicate axis names are rejected** — in a named-axis system the name is the identity, so `randn([dim, dim])` is now an error in plain words; the honest idiom is `rename` (SPEC.md updated).
- **Gradient correctness**: composite finite-difference gradcheck of the full attention path (projections, split, rename, masked softmax, multi-axis contraction).
- `examples/tiny-gpt.gva` — a character-level GPT written in pure Galva: embeddings, multi-head causal attention, Adam optimizer written in Galva itself, text generation. Trains on tinyshakespeare.
- Parser fuzzer (`crates/galva-syntax/tests/fuzz.rs`) with mutation coverage of all examples.

### Fixed

- **Gradient corruption through `rename`** (critical): the backward pass computed the inverse-renamed axes but never applied them, silently dropping gradient contributions through every renamed tensor — the entire attention pathway. Found by the finite-difference composite gradcheck; verified correct after the fix.
- **Parser infinite loop** on inputs like `fn 42 }`: error recovery stopped at a delimiter it did not consume, looping forever and filling memory (found by the fuzzer). Fixed with progress guards.
- **Parser panic** on degenerate unterminated strings produced by mutation: defensive slicing in `strip_text_part`.

### Added — modules

- **Modules work end to end** (SPEC §15): `use "./file.gva"` and `use galva.nn`, `export` controls visibility, everything private by default. Modules evaluate once in their own scope, circular imports are an error in plain words, errors inside modules render against the module's own source. The checker resolves imports statically — private names are simply not in scope, so `use` never produces false undefined-name noise.
- Fixed a checker hole the modules work exposed: interpolated expressions inside strings were never checked — `print("{undefined}")` is now caught.

### Added — static checking (M2 begins)

- **`galva check` now verifies, not just parses**: the new `galva-types` crate checks every program before it runs — name resolution with did-you-mean suggestions (`E0101`), broadcast shape mismatches by axis name (`E0201`), contraction validation (`E0201`/`E0202`), and static rejection of duplicate axis names (`E0203`).
- The checker's first law is *never a false positive*: shapes that are not statically knowable stay silent. Every runnable example — fibonacci, fizzbuzz, learn-xor, learn-mnist, tiny-gpt, kernel-norm — checks clean, enforced in CI.
- Constant folding of integer bindings, so axis sizes written as variables (`pixels = 784`) are checked with real numbers.
- **Inference through user functions**: calls are checked through the function body with the arguments' real types (depth-capped monomorphization), so shape knowledge flows through `forward(...)` instead of dying at the boundary — a mismatch inside a network is reported at the call that causes it. Repeated instantiations report each line once.
