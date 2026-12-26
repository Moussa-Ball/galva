# AGENTS.md — How to work on Galva

This file is the operating manual for every coding agent (and every human) working in this
repository. Read it fully before your first change. When this file and your habits disagree,
this file wins. When this file and `SPEC.md` disagree about the language, `SPEC.md` wins and
you fix this file in the same change.

---

## 1. What Galva is

Galva is a native, compiled programming language **dedicated to artificial intelligence**:
neural networks of every kind (text, image, audio, video, graphs, robotics, reinforcement
learning), classical machine learning, and brain-inspired computation (spiking neurons,
plasticity, event-driven simulation).

The promise, in one sentence: **a web developer can read, write and debug a transformer, and
an expert loses nothing in power or speed.**

Five pillars. Every decision must serve at least one and must not hurt any:

1. **Readable** — syntax any developer understands in minutes.
2. **Safe before running** — shapes, dtypes, devices and units are checked at compile time.
3. **Fast** — native code on CPU (LLVM) and GPU (CUDA first), whole-model optimization.
4. **Debuggable learning** — NaN tracing, gradient health, replay of a failing step, `explain`.
5. **Complete** — one grammar from a 5-line model to a hand-written GPU kernel, from a GPT to
   a spiking cortex.

## 2. Non-negotiable rules

These are hard rules. Breaking one is a bug, even if everything else works.

1. **One language.** Users write Galva only. No bindings to another programming language,
   no foreign runtime, no embedded scripting language. The compiler and runtime are written
   in Rust. Talking to the GPU driver through its C ABI (`libcuda`, cuBLAS, cuDNN) is allowed
   and expected; that is the operating-system boundary, not a binding.
2. **Truth only.** No invented benchmarks, users, adopters, testimonials, quotes, stars or
   comparisons. A performance claim exists only if a reproducible benchmark in `benches/`
   backs it, with the hardware, versions and command written next to the number. A feature is
   called "available" only if it is implemented, tested and documented. Everything else is
   "planned" or "experimental" — on the website, in the README and in the docs.
3. **English in the repository.** Code, identifiers, comments, commit messages, issues,
   specs and the English docs are in English. French appears only in the French translation
   of the website and documentation (`website/src/content/docs/fr/`).
4. **Spec first.** No language feature lands without its section in `SPEC.md`. Syntax or
   semantic changes also need an Architecture Decision Record in `docs/adr/`.
5. **Docs and website move with the code.** A change that adds or modifies user-visible
   behaviour updates, in the same change: the spec, the English docs, the French docs, the
   examples, the website status data and `CHANGELOG.md`. See §8.
6. **No deployment without explicit approval.** Never deploy the website, publish a package
   (crates.io, npm, any registry), create a release, change DNS or touch Cloudflare without
   Moussa's explicit approval in the current session. Building and previewing locally is
   always allowed.
7. **Git hygiene.** Trunk-based, decided by Moussa: commit and push to `main` as work is
   verified — `main` must always be green, never force-push, never rewrite published history.
   Commit messages never contain tool attribution footers (no "Generated with…",
   no "Co-Authored-By: <tool>").
8. **No secrets** in the repository, in logs, in test fixtures or in the website.
9. **The documents rule, the agent obeys.** `AGENTS.md`, `SPEC.md`, `ROADMAP.md`, the ADRs
   and `CHANGELOG.md` are the law of this repository. Re-read the relevant sections before
   planning and before committing; never act from memory or assumption. No rule, spec,
   directive or milestone ordering may ever be deviated from silently — if the task and
   the documents conflict, stop, surface the conflict, and let Moussa decide. If a
   document is wrong, fix the document in the same change (see §1): the documents and
   the code must never tell two different stories.

## 3. Repository layout

The target layout. Create directories when the first file needs them, not before.

```
galva/
├── AGENTS.md              # this file
├── SPEC.md                # the language specification (source of truth)
├── ROADMAP.md             # milestones and their status
├── CHANGELOG.md           # Keep a Changelog format
├── README.md
├── CONTRIBUTING.md
├── LICENSE-APACHE, LICENSE-MIT
├── Cargo.toml             # Rust workspace
├── rust-toolchain.toml    # pinned toolchain
├── crates/
│   ├── galva-syntax/      # lexer, parser, AST, source spans
│   ├── galva-diagnostics/ # error/warning model and human-friendly rendering
│   ├── galva-types/       # name resolution, type, shape, unit and device checking
│   ├── galva-tensor/      # the shared tensor engine: storage, kernels, autodiff tape —
│   │                      # one implementation, used by the interpreter AND linked into
│   │                      # every compiled binary, so both engines are exact by construction
│   ├── galva-eval/        # the reference interpreter (correctness oracle) — named `eval`
│   │                      # rather than the originally planned `interp`
│   ├── galva-tokenizer/   # the trainable BPE tokenizer engine, shared by both sides
│   ├── galva-codegen-llvm/# native CPU code generation
│   ├── galva-runtime-native/ # the runtime linked into compiled executables: tensors,
│   │                      # lists, objects, closures, printing — ownership-exact
│   ├── galva-cli/         # the `galva` binary
│   ├── galva-ir/          # planned (M11, per ADR 0016): tensor IR serving optimizer and CUDA backend
│   ├── galva-opt/         # planned (M11, per ADR 0016): cross-op fusion into GPU kernels, memory planning
│   ├── galva-cuda/        # CUDA runtime plumbing (M6, ADR 0017): dynamic driver/cuBLAS
│   │                      # loading, context, memory, module management, kernel inventory
│   ├── galva-codegen-cuda/# planned (M11 fusion work): IR-driven PTX generation
│   ├── galva-debug/       # planned (M7): watch, nan trace, replay, explain
│   └── galva-lsp/         # planned: language server — first brick of Galva Studio
│                          # construction, resequenced there by ADR 0020
├── std/                   # the standard library, written in Galva (.gva)
├── examples/              # runnable examples, each one covered by the test suite
├── examples-planned/      # planned-syntax examples: they parse, fail `galva run`,
│   │                      # and move back to examples/ the day their milestone lands
├── tests/                 # cross-crate and end-to-end tests (golden files)
├── benches/               # reproducible benchmarks
├── fuzz/                  # planned: cargo-fuzz targets — parser fuzzing exists today as the
│   │                      # procedural never-panic fuzzer in crates/galva-syntax/tests/fuzz.rs
├── docs/adr/              # Architecture Decision Records: NNNN-short-title.md
├── editors/vscode/        # the shared TextMate grammar (the website's highlighting
│                          # reads it) — no VS Code extension: removed by ADR 0020
└── website/               # Astro site: landing, docs (EN + FR), blog, playground later
```

Dependency direction is strictly downward:
`cli → codegen/eval → types → syntax → diagnostics`, with `galva-tensor` and
`galva-tokenizer` as leaf crates shared by both engines (they depend on nothing Galva).
`galva-runtime-native` wraps `galva-tensor`/`galva-tokenizer` with the ownership layer and
is linked into compiled programs — it is not a cargo dependency of `galva-cli` (see §10).
No cycles. No crate depends on `galva-cli`.

## 4. Technology choices

| Area | Choice | Notes |
|---|---|---|
| Compiler and runtime | Rust, stable channel, pinned in `rust-toolchain.toml` | Edition 2024 |
| CPU code generation | LLVM through `inkwell` | Pin one LLVM major version, document it in README |
| GPU | CUDA driver API (loaded dynamically), cuBLAS/cuDNN for dense ops, generated PTX for fused ops | ROCm, Metal, Vulkan later behind the same backend trait |
| Diagnostics rendering | hand-rolled in `galva-diagnostics` — the deliberate choice: the rendering style is a product surface (SPEC §16) and neither `ariadne` nor `codespan-reporting` matched it exactly; snapshot-tested with `insta` | |
| Snapshot tests | `insta` | Parser output, diagnostics, `explain` output |
| Gradient/shape verification | finite-difference gradchecks (`galva-tensor/tests/gradcheck.rs`) and byte-exact oracle parity | The deliberate choice over `proptest`: correctness is verified against measured ground truth, not algebraic properties — `proptest` remains available if the shape algebra grows beyond what parity covers |
| Benchmarks | reproducible shell harnesses in `benches/` (`/usr/bin/time`, fixed workloads) — the deliberate choice over `criterion`: the claims are end-to-end wall-time and memory of real programs, which shell harnesses measure directly and transparently | |
| Website | Astro + Starlight for docs, custom pages for landing | i18n EN (default) + FR |

Dependency policy:

- Add a dependency only when writing it ourselves is clearly worse. Prefer well-maintained,
  widely used crates. Record significant ones (LLVM binding, diagnostics, CUDA loading) in an ADR.
- Use the package manager (`cargo add`, `yarn add` in `website/`) and pin versions. Prefer releases
  published at least 7 days ago. No `*`, no `latest`, no unbounded ranges.
- Run `cargo deny check` and `cargo audit` before adding or upgrading. Never weaken their
  configuration, or any security setting, to make a build pass — report the problem instead.

## 5. Engineering standards

### Rust code

- `cargo fmt` clean, `cargo clippy --workspace --all-targets -- -D warnings` clean.
- Library crates: no `unwrap()`, `expect()`, `panic!` or `todo!` on user-reachable paths.
  Errors are typed (`thiserror`) and user errors become diagnostics, never panics.
  A compiler crash on any input is a bug; the fuzzers exist to find them.
  Internal invariants are the one honest exception: `expect("inside a function")` is correct
  when the compiler's own state machine guarantees the condition — the panic then means a
  compiler bug, never a user error, and the message names the broken invariant. The proof
  that user input cannot reach them is the fuzzer, not the reading: parse, check and codegen
  are all covered by never-panic fuzz targets (`galva-syntax/tests/fuzz.rs`,
  `galva-codegen-llvm/tests/fuzz.rs`), and every panic they find is fixed at the root.
- `unsafe` only in `galva-runtime-native`, `galva-codegen-*`, `galva-cuda` and FFI calls. Every
  `unsafe` block has a `// SAFETY:` comment explaining why it is sound; the workspace lint
  `clippy::undocumented_unsafe_blocks` enforces it.
- Public items have doc comments. Modules start with a `//!` paragraph saying what they do.
- Prefer small, pure functions and plain data. No global mutable state.
- Comments explain *why*, not *what*. Do not leave commented-out code.

### Compiler architecture rules

- Every AST, IR and diagnostic node carries a source span. Every diagnostic points at code.
- The interpreter (`galva-eval`) is the **correctness oracle**. Every backend is tested
  against it on the same programs, with documented numerical tolerances per dtype.
- Shapes, dtypes, units and devices are part of the type. Never defer a check to runtime when
  it can be done at compile time. When a check must be dynamic, say so in the spec.
- Deterministic by default: same seed, same data order, same hardware → same result. Any
  non-deterministic kernel must be opt-in and documented.

### Diagnostics are a product

Error messages are the first thing a new user meets. Each one:

1. says what is wrong in plain English, in one line, without jargon when possible;
2. points at the exact code;
3. explains **why** (where the conflicting value came from);
4. proposes a **fix** when one is likely;
5. has a stable code (`E0001`…) and a page in the docs explaining it with an example.

Snapshot-test every diagnostic. A diagnostic change is a user-visible change (§8).

## 6. Testing requirements

| Kind | Where | Required for |
|---|---|---|
| Unit tests | next to the code | every function with logic |
| Snapshot tests | `insta` | parser, diagnostics, `galva explain`, IR dumps |
| Golden end-to-end tests | `tests/` | every language feature: `.gva` input → expected output or diagnostic |
| Gradient checks | `crates/galva-tensor/tests/gradcheck.rs` | every differentiable op, against finite differences, on the CPU and on the GPU |
| Backend parity | `crates/galva-codegen-llvm/tests/parity.rs` | every compiled feature byte-exact vs the interpreter oracle (105 programs) |
| Examples | `examples/` | every example builds and runs in the workspace tests (small sizes) |
| Docs samples | `crates/galva-cli/tests/docs_samples.rs` | every `galva` block in the website docs, EN and FR: complete programs check clean, intentional errors produce exactly their documented code, fragments stay grammatical, planned samples must not compile — the marker is removed when the feature lands |
| Fuzzing | `crates/galva-syntax/tests/fuzz.rs`, `crates/galva-codegen-llvm/tests/fuzz.rs` | parser, type checker and codegen must never panic — mutated valid programs travel parse → check → compile |
| Benchmarks | `benches/` | any performance claim |

Bug fixes start with a failing test that reproduces the bug.

GPU tests are marked so they skip cleanly on machines without a GPU, and run on the dev
machine (see §11). Never mark a failing test as ignored to get green; fix it or report it.

## 7. Workflow for every change

1. **Understand.** Read the relevant part of `SPEC.md`, `ROADMAP.md` and the code you touch.
   Search before building: the thing may already exist.
2. **Plan.** For anything bigger than a small fix, write the plan in your task list first.
   For language changes, update `SPEC.md` and write the ADR before code.
3. **Test first.** Write the failing test or golden file.
4. **Implement** the smallest complete version. No half-features behind no flag.
5. **Verify** with the commands in §10. All must pass.
6. **Document**: docs EN + FR, examples, website status, `CHANGELOG.md` (§8).
7. **Self-review** the diff as a strict reviewer: naming, edge cases, error paths, dead code,
   leftover debug output, honesty of every claim in docs.
8. **Commit** in focused commits using Conventional Commits:
   `feat(syntax): parse pipe operator`, `fix(types): reject mismatched axes in dot`,
   `docs(website): add French page for layers`. Body explains *why*. No attribution footers.

Work trunk-based on `main` (Moussa's decision) — keep it always green: verify before every push.

## 8. Documentation and website: they grow with the language

The website is not a later task. It is built from the first milestone and updated at every
step, so that at any moment it shows exactly what Galva can do today.

### Structure (`website/`)

- **Landing page** (`/`, `/fr/`): the promise, a real code example, the five pillars, honest
  status, call to action (GitHub, docs).
- **Docs** (Starlight, `website/src/content/docs/{en,fr}/`):
  - *Getting started*: install, first model, first training.
  - *Learn Galva*: a guided tour for web developers, one concept per page.
  - *Guides*: transformers, vision, audio, RL/robotics, spiking neurons, fine-tuning, deployment.
  - *Language reference*: generated from or kept in sync with `SPEC.md`.
  - *Standard library reference*: generated from doc comments in `std/`.
  - *Diagnostics*: one page per error code.
  - *Debugging learning*: watch, NaN trace, replay, explain.
- **Roadmap** page rendered from `website/public/status.json`.
- **Changelog** page rendered from `CHANGELOG.md`.
- **Blog** for milestone announcements (only when the milestone is truly done).

### Rules

- English is the source. Every English page has a French page **in the same change**.
  The French is written natively and naturally (not word-for-word), with correct accents and
  typography (non-breaking space before `: ; ! ?`, « guillemets »). Code stays in English
  in both languages; prose and comments in prose examples are translated.
- Every page states the status of what it describes: `Available`, `Experimental` or `Planned`.
- Every code sample on the site is a real file checked by the workspace tests (`examples/` or doc tests).
  A sample that does not compile with the current compiler must be marked `Planned`.
- `website/public/status.json` is updated whenever a roadmap item changes state.
- SEO: unique title and description per page and language, one `h1`, canonical URLs,
  `hreflang` alternates EN↔FR, sitemap, Open Graph image per page type.

### Design: premium, calm, precise

The site must feel like the finest developer tools on the market — calm, precise,
crafted — never like a template.

- **Dark-first** with a refined light theme. Deep near-black background, one electric accent
  (the "galvanic spark", a cyan-to-violet range), neutral greys with real contrast.
- **Typography**: one excellent sans-serif for text, one monospace for code, a strict type
  scale, generous line height, comfortable line length (60–75 characters).
- **Code is the hero**: beautiful syntax highlighting with a custom Galva grammar (TextMate
  grammar shared with `editors/vscode/`), copy buttons.
- **Motion**: subtle and purposeful (a spark or signal travelling along a neuron in the hero,
  soft transitions). Respect `prefers-reduced-motion`.
- **Accessibility**: WCAG 2.2 AA minimum, keyboard navigation, visible focus, alt text,
  semantic HTML.
- **Performance budget**: no client-side scripts by default (Astro islands only when needed),
  Lighthouse ≥ 95 on every category for landing and docs, self-hosted fonts, optimized images.
- Design tokens (colors, spacing, radii, type scale) live in one place and are reused. No
  ad-hoc values.

## 9. Language design rules (for agents changing the language)

Read `SPEC.md` §1 (design principles) before any syntax change. In short:

- **As simple as possible.** If a developer coming from the web would hesitate, redesign.
  Prefer words (`and`, `or`, `not`, `run`, `every`, `when`) over symbols. No `this`, no `new`,
  no semicolons, no `undefined`.
- **One obvious way.** Do not add a second syntax for something that already has one.
- **Names over positions.** Axes, arguments and options are named. No negative indices into
  shapes, no magic dimension numbers.
- **Progressive power.** Every high-level construct must be expressible with lower-level
  Galva constructs that the user can read in `std/`. No hidden magic that only the compiler
  can do, except optimizations that do not change results.
- **Errors at compile time.** A new feature that can only fail at runtime needs a strong
  justification in its ADR.
- Every new keyword, operator or rule needs: spec section, ADR, parser + checker tests,
  golden tests, docs EN + FR, at least one example.

## 10. Verification commands

Run before every commit that touches the corresponding area. All must pass.

```bash
# Rust workspace
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo deny check            # licenses, advisories, duplicate deps

# galva-runtime-native is linked into compiled programs at user-build time, so it
# is NOT a cargo dependency of galva-cli: `cargo build -p galva-cli` alone can leave
# a stale libgalva_runtime_native.a in target/. After touching the runtime, rebuild
# it explicitly IN THE PROFILE YOU TEST WITH — the debug CLI links the debug archive
# beside it first, the release archive is only a fallback (and optimized kernels for
# real runs) — or build the whole workspace before testing compiled binaries:
cargo build -p galva-runtime-native            # what the debug CLI links
cargo build -p galva-runtime-native --release  # what release builds and real runs link

# Examples and the standard library (examples-planned/ holds programs that do not run yet)
cargo run -p galva-cli -- check examples/ std/

# Website
cd website && yarn install --immutable && yarn build && yarn check
```

Update this section when a new command becomes part of the standard checks.

## 11. Development environment (Moussa's machine)

- Linux, NVIDIA GeForce GTX 1650 (4 GB, compute capability 7.5 / sm_75), driver 595.x,
  CUDA toolkit 12.0. GPU tests and examples must fit in 4 GB at their test size.
- Node 22, Yarn 3.6.4 for the website (the `packageManager` field in `website/package.json` pins it).
- Rust: toolchain pinned in `rust-toolchain.toml`; a `stable` default also exists for tooling.
- LLVM 18 is installed (Ubuntu noble `llvm-18-dev` packages) and documented in the README;
  `inkwell` links the system library.
- Never use `sudo` from an agent. If a system package is needed, ask Moussa to install it.

## 12. Definition of done

A change is done when **all** of these are true:

- [ ] Spec and ADR updated (language changes).
- [ ] Tests written first, now passing; no ignored or skipped tests added to hide failures.
- [ ] `fmt`, `clippy -D warnings`, `test`, `deny` pass; website builds if touched.
- [ ] Diagnostics added or changed are snapshot-tested and documented.
- [ ] Docs updated in English **and** French; examples compile; status labels honest.
- [ ] `website/public/status.json` and `CHANGELOG.md` updated if user-visible.
- [ ] No invented claim anywhere; every number has a reproducible source.
- [ ] Focused Conventional Commits, no attribution footers, nothing pushed or deployed
      without approval.

## 13. Order of work

Follow `ROADMAP.md` milestone by milestone. Do not start a milestone before the previous one
meets its exit criteria, except website and docs work, which runs alongside every milestone.
When a milestone is finished: update `ROADMAP.md`, `status.json`, `CHANGELOG.md`, write the
docs pages for what became available, then stop and summarize what was done and what is next.
