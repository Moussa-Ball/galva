#!/bin/bash
# The standing kernel measurement — see benches/README.md.
# Fixed workload: 200 training steps + 20 generation steps of tiny-gpt.
set -e
cd "$(dirname "$0")/.."
tmp=examples/.bench-tmp.gva
sed 's/steps = 2000/steps = 200/; s/for step in 0\.\.120/for step in 0..20/' examples/tiny-gpt.gva > "$tmp"
trap 'rm -f "$tmp"' EXIT
echo "wall time (best of 2):"
for i in 1 2; do
  /usr/bin/time -v ./target/release/galva run "$tmp" > /dev/null 2>/tmp/galva-bench-time.log || true
  grep Elapsed /tmp/galva-bench-time.log | awk '{print "  " $8}'
done
echo "profile split:"
GALVA_PROFILE=1 ./target/release/galva run "$tmp" 2>&1 >/dev/null | head -1
