#!/usr/bin/env bash
set -euo pipefail

WILOR_ROOT="${WILOR_ROOT:-$HOME/projects/WiLoR}"
BENCH_ROOT="${BENCH_ROOT:-$HOME/projects/WiLoR_RB40}"
TOOL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_NAME="selective_gamma_clahe"

if [[ "${CONDA_DEFAULT_ENV:-}" != "wilor" ]]; then
  echo "Please run first: conda activate wilor"
  exit 1
fi

python -c "import cv2, torch; assert torch.cuda.is_available()" >/dev/null

python "$TOOL_ROOT/lowlight_enhance.py" \
  --input-root "$BENCH_ROOT/images/low_light" \
  --output-root "$BENCH_ROOT/images_improved" \
  --splits-csv "$BENCH_ROOT/metadata/splits.csv" \
  --split pilot \
  --method gamma_clahe \
  --run-name "$RUN_NAME" \
  --dark-threshold 0.10 \
  --levels L2 L3 L4

for level in L2 L3 L4; do
  input_dir="$BENCH_ROOT/images_improved/$RUN_NAME/pilot/$level"
  output_dir="$BENCH_ROOT/results/improved/$RUN_NAME/pilot/$level"
  if find "$output_dir" -maxdepth 1 -type f -print -quit 2>/dev/null | grep -q .; then
    echo "Output directory is not empty: $output_dir"
    echo "Move or rename it before rerunning, so stale OBJ files cannot affect counts."
    exit 1
  fi
  mkdir -p "$output_dir"
  (
    cd "$WILOR_ROOT"
    python demo.py \
      --img_folder "$input_dir" \
      --out_folder "$output_dir" \
      --save_mesh \
      --fast
  )
done

python "$TOOL_ROOT/summarize_outputs.py" \
  --bench-root "$BENCH_ROOT" \
  --run-name "$RUN_NAME" \
  --split pilot \
  --levels L2 L3 L4

echo
echo "Selective pilot completed:"
echo "  $BENCH_ROOT/results/improved/$RUN_NAME/pilot/summary_detection.csv"
