#!/bin/bash
# The fused-adam A/B measurement — the M6 slice-7 optimizer-fusion evidence.
# Same interpreter binary, same session, two tiny-gpt twins differing only in
# the optimizer call: std adam() (fused engine primitive) against the unfused
# composition written out by hand, bit-identical losses. The binary is one
# and the same, satisfying the standing methodology rule (cross-build
# comparisons are worthless at the 15% level — README).
set -e
cd "$(dirname "$0")/.."

make_twins() {
  python3 - <<'PY'
src = open('examples/tiny-gpt.gva').read()
src = src.replace('steps = 2000', 'steps = 200').replace('for step in 0..120', 'for step in 0..20')
unfused_def = '''
fn unfusedAdam(p, m, v, lrT) {
  g = p.grad
  beta1 = 0.9
  beta2 = 0.999
  eps = 1e-8
  mNext = (m * beta1 + g * (1.0 - beta1)).detach()
  vNext = (v * beta2 + g * g * (1.0 - beta2)).detach()
  pNext = (p - mNext * lrT / (vNext ** 0.5 + eps)).detach()
  return [pNext, mNext, vNext]
}
'''
u = src.replace('use galva.optim\n', 'use galva.optim\n' + unfused_def, 1)
u = u.replace('adam(allParams[i], ms[i], vs[i], lrT)', 'unfusedAdam(allParams[i], ms[i], vs[i], lrT)')
open('examples/.bench-tiny-unfused.gva', 'w').write(u)
open('examples/.bench-tiny-fused.gva', 'w').write(src)
PY
}
make_twins
trap 'rm -f examples/.bench-tiny-unfused.gva examples/.bench-tiny-fused.gva' EXIT

# Bit-identity first — the fusion is meaningless if the losses diverge. Pin
# each device explicitly: `auto` would make the nominal CPU check run on CUDA.
u_loss=$(./target/release/galva run --device cpu examples/.bench-tiny-unfused.gva 2>/dev/null | grep 'step 100')
f_loss=$(./target/release/galva run --device cpu examples/.bench-tiny-fused.gva 2>/dev/null | grep 'step 100')
echo "bit check cpu: unfused [$u_loss] fused [$f_loss]"
u_loss=$(./target/release/galva run --device cuda examples/.bench-tiny-unfused.gva 2>/dev/null | grep 'step 100')
f_loss=$(./target/release/galva run --device cuda examples/.bench-tiny-fused.gva 2>/dev/null | grep 'step 100')
echo "bit check cuda: unfused [$u_loss] fused [$f_loss]"

for dev in cpu cuda; do
  echo "== $dev (alternating, best of 3 each) =="
  for i in 1 2 3; do
    for arm in unfused fused; do
      /usr/bin/time -v ./target/release/galva run --device "$dev" "examples/.bench-tiny-$arm.gva" >/dev/null 2>/tmp/galva-ab-time.log || true
      echo "  $arm run$i: $(grep Elapsed /tmp/galva-ab-time.log | awk '{print $8}')"
    done
  done
done
