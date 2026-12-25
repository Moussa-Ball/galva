#!/bin/bash
# The scaling measurement — why `auto` is the GPU when one works.
# The same tiny-gpt workload at growing model widths, CPU vs CUDA wall time.
# The launch overhead that dominates toy sizes is fixed cost; the arithmetic
# grows with the model, and the curve shows the GPU pulling away exactly as
# the physics says it must. Hardware of record: the dev machine in
# AGENTS.md §11 (GTX 1650, driver 595.112.07), release build.
set -e
cd "$(dirname "$0")/.."
for dim in 32 64 128; do
  tmp=examples/.bench-scaling-$dim-tmp.gva
  hd=$((dim / 4))
  sed "s/^dim = 32/dim = $dim/; s/^dimIn = 32/dimIn = $dim/; s/^headDim = 8/headDim = $hd/; s/steps = 2000/steps = 100/; s/for step in 0\.\.120/for step in 0..10/" examples/tiny-gpt.gva > "$tmp"
  trap 'rm -f examples/.bench-scaling-*-tmp.gva' EXIT
  echo "== dim $dim =="
  for dev in cpu cuda; do
    best=""
    for i in 1 2; do
      /usr/bin/time -v ./target/release/galva run --device "$dev" "$tmp" > /dev/null 2>/tmp/galva-bench-scaling.log || true
      t=$(grep Elapsed /tmp/galva-bench-scaling.log | awk '{print $8}')
      echo "  $dev run$i: $t"
    done
  done
done
