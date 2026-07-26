#!/usr/bin/env bash
set -euo pipefail

# Run from WSL after editing these two paths if necessary.
WILOR_ROOT="${WILOR_ROOT:-$HOME/projects/WiLoR}"
BENCH_ROOT="${BENCH_ROOT:-$HOME/projects/WiLoR_RB40}"

cd "$WILOR_ROOT"

run_condition() {
  local relative_folder="$1"
  local result_name="$2"
  python demo.py \
    --img_folder "$BENCH_ROOT/images/$relative_folder" \
    --out_folder "$BENCH_ROOT/results/baseline/$result_name" \
    --save_mesh \
    --fast
}

run_condition "clean" "clean"

for level in L1 L2 L3 L4; do
  run_condition "low_light/$level" "low_light_$level"
done

for level in B1 B2 B3 B4; do
  run_condition "motion_blur/$level" "motion_blur_$level"
done

echo "Primary benchmark inference finished."
