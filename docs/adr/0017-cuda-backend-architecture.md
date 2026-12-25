# 0017 — CUDA backend architecture (M6)

- **Status:** accepted
- **Date:** 2026-12-16
- **Amended:** 2026-12-25 — tolerance rule (§2), device selection (§5), convolution
  crossing (§6). Each amendment is written in place, next to the decision it changes.

## Context

M6 brings the GPU to Galva: the roadmap names device management, cuBLAS/cuDNN
dispatch, generated PTX for fused ops and parity tests, and its exit criterion is
the M4 GPT training on the GTX 1650 dev machine with parity inside documented
tolerances. The dev machine is measured ready: GTX 1650 (4 GB, sm_75), driver
595.112.07, CUDA toolkit 12.0 with ptxas (PTX ISA 8.0), cuBLAS 12.0.2.224,
cuDNN 9.10.2, and the full driver API surface loadable from `libcuda.so.1`.

The architectural problem is real and must be stated plainly: `Tensor` today is
a CPU struct whose `data: Vec<f32>` field is public and read directly at roughly
a hundred sites across `galva-tensor`, `galva-eval` and `galva-runtime-native`.
There is no storage abstraction. Every design decision below is measured against
the non-negotiables: the interpreter remains the correctness oracle (§5),
determinism is the default (§5), truth in benchmarking (§2), and both engines —
interpreter and compiled — share one tensor implementation, so a backend added
to `galva-tensor` serves both at once.

Two honest facts shape everything:

1. **Device residency is the only design that can ever win.** Op-level offload
   (copy operands in, compute, copy result out, per op) pays two PCIe round
   trips per operation. On tiny-gpt's tensors (a 32×32 f32 matrix is 4 KB, a
   whole step touches hundreds of ops) the transfer cost per op is of the same
   order as the compute itself, and on larger models it is pure loss: the bus
   never amortizes. PyTorch and JAX are device-resident for this reason, not
   by taste. Per-op offload would be a permanent performance ceiling shipped
   in the first slice — exactly the kind of shortcut this project exists to
   refuse.

2. **Tiny-gpt may never be faster on this GPU, and that is fine.** The M5
   census already showed its matmuls are microscopic. M6's exit is correctness
   on the GPU — parity — and the capability it proves is what larger models
   need. Speed is measured and published honestly, whatever it says.

## Decision

### 1. Storage becomes an enum; tensors are device-resident

`Tensor.data: Vec<f32>` becomes `Tensor.storage: Storage`:

```rust
pub enum Storage {
    Cpu(Vec<f32>),
    Cuda(CudaBuffer),   // device allocation, exact length, owned
}
```

The enum lives in `galva-tensor`; the CUDA allocation type lives in the new
leaf crate `galva-cuda` (below). Every op dispatches on the storage of its
inputs: CPU tensors run the existing kernels unchanged — **zero regression is
the acceptance test of the refactor slice** — CUDA tensors run CUDA kernels.
Mixing devices in one op is an error in plain words, never a silent transfer.
Direct field access migrates to accessors; host reads of CUDA tensors (printing,
`item`-like extraction, data export) go through one explicit transfer function,
so every host transfer in the codebase greps to one place.

### 2. Determinism is kept: within-device byte-exact, cross-device documented tolerance

GPU kernels are written deterministic: reductions use fixed-order tree
reduction for a fixed shape and launch configuration, no floating-point
atomics, no occupancy-dependent accumulation order. Because both engines share
the same kernels through `galva-tensor`, **compiled-vs-interpreted parity stays
byte-exact within each device** — the parity culture survives intact. What
changes is cross-device: GPU summation order differs from the CPU's, and f32 is
not associative. SPEC gains the documented tolerance the roadmap exit already
anticipates: cross-device comparisons use a relative tolerance of 1e-5
(absolute 1e-6 near zero) per element, and the parity harness carries both
modes explicitly — byte-exact within-device, tolerance cross-device, never a
silent mix. Deterministic-by-default keeps its meaning: same seed, same data,
same hardware, same device — same bits.

*Amendment, 2026-12-25.* "Relative 1e-5, absolute 1e-6 near zero" left the switch
between the two undefined, and measurement exposed it: near their zeros `sin` and
`cos` differ by 6e-3 in relative terms while the absolute difference stays around
1e-6. The rule is now one formula, the one numerical test suites conventionally use,
and the only bound the single-operation tests assert:
`|cpu - gpu| <= 1e-6 + 1e-5 * |cpu|`, per element, for one operation given identical
inputs. It does not bound a whole training run, where differences compound.

### 3. Kernels: cuBLAS for contraction, generated PTX for everything else, cuDNN deferred

- `contract` dispatches to cuBLAS `sgemm` — the census's dominant op (46.5% of
  wall time) — with the arrange-in/arrange-out contract documented: operand
  canonicalization happens on-device, not through the host.
- Elementwise unary/binary, reductions, softmax, gather, concat, arrange and
  the mask constructors are generated PTX — hand-written templates at first,
  loaded once per process through the driver API. The tensor IR and fusion of
  elementwise chains into single kernels (the upside ADR 0016 sequenced to M6)
  is a later slice inside this milestone, built on measured residency, not
  before it.
- cuDNN is deferred with reasons: its stronghold is convolution, and the M6
  exit program — the transformer — has none. Convolutions keep their CPU
  kernels on the CPU device; if a CUDA conv lands it is its own measured slice.
  This is written here so the roadmap phrase "cuBLAS/cuDNN dispatch" is read
  with its honest scope: cuDNN present, loadable, unused until a measurement
  justifies it.

### 4. FFI: hand-rolled dynamic loading, `unsafe` quarantined

The driver API and cuBLAS are loaded dynamically (`libloading`, a single
small well-maintained crate, pinned) exactly as §4 prescribes — no link-time
CUDA dependency, binaries stay portable to GPU-less machines. The binding
surface is written by hand (~30 driver entry points, ~5 cuBLAS): small enough
to audit, big enough to matter. All `unsafe` lives in `galva-cuda`'s FFI
module with `// SAFETY:` comments per §5. The CUDA context is explicit,
created once per process behind a `Send`-able owner, never global mutable
state — device selection travels as a value.

### 5. Device selection is opt-in during the milestone; `auto` is measured before it flips

SPEC says `device: auto` — best GPU otherwise CPU — and also records the
transition state ("the interpreter is the CPU device today"). The honest
sequencing: CUDA execution is first reached explicitly (`galva run --device
cuda`, the same flag for `build`), with CPU the default, so the oracle's
numerics on existing programs do not silently shift mid-milestone. The
`auto` policy — which tensors, which size classes, transfer amortization —
is then **measured** on real workloads and SPEC is updated with what auto
means, in the same change that flips it. Placement by size threshold was
considered and rejected as unpredictable: Galva's user must be able to reason
about where a tensor lives — explicitness over cleverness, the same reason
hidden copies were rejected in ADR 0016.

*Amendment, 2026-12-25.* The measurement came in and `auto` is now the default: the
GPU when one opens, the CPU otherwise (`benches/device-times.sh`, `benches/scaling.sh`).
Only `auto` may fall back. A device requested by name, by flag or by `GALVA_DEVICE`, is
honored or fails with the reason; an unknown `GALVA_DEVICE` value is an error. Running
out of GPU memory is an error too, never a silent move to the CPU.

### 6. Ops without a CUDA kernel refuse in plain words — no silent fallback

During the milestone, an op asked to run on CUDA tensors without a kernel
fails with a message naming the op — a coverage gap is information, and a
silent transfer-to-CPU would hide exactly the performance cliffs the
benchmarks exist to expose. Coverage completeness for the training surface
is the milestone's content, so the refusal list shrinks to empty for that
surface by construction.

*Amendment, 2026-12-25.* Convolution is the one exception, and it is a deliberate one.
Once `auto` selected the GPU by default, refusing would have broken programs that ran
the day before, for a reason their author never chose. `conv1d` and `conv2d` therefore
copy operands down, compute on the host and return results and gradients to the device.
The cost is documented and visible in the op census, which counts each crossing. Mixing
a CPU operand with a GPU operand is still refused. CUDA convolution kernels are M10
work; when they land the crossing goes away. No other operation may cross.

### 7. Backward rides free — and is verified on device

`backward` is written in terms of the public ops; once those dispatch on
storage, gradient computation executes on device unchanged. Gradchecks
(finite differences) already exist per rule; the CUDA slice adds device-side
gradchecks — same finite-difference method, tensors resident on the GPU —
rather than trusting forward parity to imply backward correctness.

### 8. Crate layout

`galva-cuda` — new leaf crate: dynamic loading, device/context/memory/module
management, the PTX kernel inventory, cuBLAS dispatch. `galva-tensor` depends
on it; the dependency direction stays downward. The layout line in AGENTS.md
is updated in the same change: `galva-codegen-cuda` remains the planned home
of IR-driven PTX *generation* (the fusion slice); runtime CUDA plumbing is
`galva-cuda`, and the rename is honest about what each crate is.

## Alternatives considered

- **Op-level offload with the CPU struct untouched**: smallest diff, and a
  permanent ceiling — the transfer arithmetic in the context section. Rejected.
- **A parallel `GpuTensor` type and engine**: duplicates the engine and breaks
  the one-implementation oracle architecture that keeps interpreter and
  compiled binaries exact by construction. Rejected.
- **A backend trait now** (CPU/CUDA/ROCm/Metal behind one object-safe
  interface): the abstraction has exactly one implementor today and its
  honest shape is unknowable until CUDA exists; the enum is the seam, and the
  trait — which §4 still anticipates for ROCm/Metal — is extracted when a
  second backend teaches us what it must be. Designing it now would be
  speculation, not architecture.
- **Linking CUDA at build time** (`-lcuda`): simpler FFI, and every compiled
  Galva binary then refuses to start on GPU-less machines — the website's
  first-run experience depends on binaries running anywhere. Rejected.
- **Using the `cuda-driver-sys`/`cublas-sys` crates**: binding breadth we do
  not need, maintenance of uneven quality, and the hand-written surface is
  small and fully auditable; dependency policy prefers writing when clearly
  reasonable. The one crate taken — `libloading` — is the narrow,
  well-maintained standard for the single hard part (safe dynamic loading).

## Consequences

- The storage refactor touches every direct `.data` access (~100 sites);
  mechanical, compiler-driven, verified by the full CPU parity suite staying
  byte-exact with zero kernel changes.
- SPEC gains: the cross-device tolerance contract, the explicit-device
  transition wording, and the measured `auto` policy when it lands.
- GPU tests skip cleanly without a GPU and run on the dev machine (§6),
  keyed off device presence, never hard-coded to Moussa's machine.
- Benchmarks in `benches/` publish CPU-vs-GPU wall times with hardware and
  commands — including the honest possibility that tiny-gpt is slower on GPU.
- The fuzzers gain a device dimension eventually; never-panic coverage of the
  CUDA dispatch paths is part of the milestone, not an afterthought.
