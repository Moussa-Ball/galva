# Benchmarks

Every performance claim in this repository must be reproducible: hardware,
versions and command written next to the number (AGENTS.md §2).

## `kernel-times.sh` — the standing interpreter/kernel measurement

Measures wall time of a fixed tiny-gpt workload (200 training steps + 20
generation steps, so the run fits in seconds) plus the `GALVA_PROFILE=1`
forward/backward/dispatch split. Run it before and after any kernel or
compiler change; record both numbers in the commit message or changelog.

```bash
bash benches/kernel-times.sh
```

Hardware of record for the numbers published so far: the dev machine in
AGENTS.md §11 (Linux, GTX 1650 — though this workload is pure CPU), rustc
pinned in `rust-toolchain.toml`, `--release` build.

## History

| Date | Commit | Wall time | Note |
|---|---|---|---|
| 2026-12-07 | before kernel work | 1:12 (72 s) | baseline |
| 2026-12-07 | binary fast paths | 56 s | same-shape + scalar, incremental walk |
| 2026-12-07 | batched-canonical contract | 19.6 s | contiguous rank-1-update matmul loops |
| 2026-12-07 | arrange incremental | 6.96 s | used everywhere in backward |
| 2026-12-07 | reduce incremental | 4.37 s | 16.4× vs baseline overall |
