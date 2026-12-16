#!/bin/bash
# The device comparison measurement — the M6 crossover evidence.
# Same fixed tiny-gpt workload on CPU and CUDA, wall time each.
# Hardware of record: the dev machine in AGENTS.md §11 (GTX 1650, driver
# 595.112.07, CUDA 12.0 toolchain), release build.
set -e
cd "$(dirname "$0")/.."
tmp=examples/.bench-device-tmp.gva
sed 's/steps = 2000/steps = 200/; s/for step in 0\.\.120/for step in 0..20/' examples/tiny-gpt.gva > "$tmp"
trap 'rm -f "$tmp"' EXIT
for dev in cpu cuda; do
  echo "== $dev =="
  for i in 1 2; do
    /usr/bin/time -v ./target/release/galva run --device "$dev" "$tmp" > /dev/null 2>/tmp/galva-bench-time.log || true
    grep Elapsed /tmp/galva-bench-time.log | awk '{print "  " $8}'
  done
done
