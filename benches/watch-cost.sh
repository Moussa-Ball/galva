#!/bin/bash
# The watch overhead measurement — the M7 cost evidence (SPEC §17: watch is
# the default for training with a cost goal of a few percent, MEASURED).
# Same fixed tiny-gpt workload, CPU and CUDA, watch on vs --debug off.
# Hardware of record: the dev machine in AGENTS.md §11 (GTX 1650, driver
# 595.112.07, CUDA 12.0 toolchain, LLVM 18), release build.
set -e
cd "$(dirname "$0")/.."
tmp=examples/.bench-watch-tmp.gva
sed 's/steps = 2000/steps = 200/' examples/tiny-gpt.gva > "$tmp"
trap 'rm -f "$tmp"' EXIT
for dev in cpu cuda; do
  for mode in off watch; do
    best=999
    for i in 1 2 3; do
      /usr/bin/time -f "%e" ./target/release/galva run --device "$dev" --debug "$mode" "$tmp" > /dev/null 2>/tmp/galva-watch-time.log || true
      t=$(tail -1 /tmp/galva-watch-time.log)
      awk -v t="$t" -v b="$best" 'BEGIN{exit !(t<b)}' && best=$t
    done
    echo "$dev $mode: ${best}s"
  done
done
