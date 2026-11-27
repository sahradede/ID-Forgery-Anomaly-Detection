#!/usr/bin/env bash
# Rerun all SIDTD experiments on images with an equal JPEG history (data/sidtd_q75x2).
# Safe to restart: finished runs are skipped, an interrupted baseline continues from last.pt.
# Usage (from the project root, environment active):  caffeinate -i bash scripts/rerun_equal.sh
set -euo pipefail
export PYTORCH_ENABLE_MPS_FALLBACK=1
mkdir -p results/logs

echo "== Equalized image copy"
python -m src.data.normalize_jpeg

for seed in 42 43 44; do
  for forgeries in inpaint all; do
    dir="results/baseline/${forgeries}_equal_s${seed}"
    if [ -f "$dir/metrics.json" ]; then
      echo "== Baseline $forgeries seed $seed: done, skipped"
      continue
    fi
    echo "== Baseline $forgeries seed $seed"
    python -m src.models.baseline --train-forgeries "$forgeries" --epochs 30 --seed "$seed" --resume \
      2>&1 | tee "results/logs/baseline_${forgeries}_s${seed}.log"
  done
done

if [ -f results/field_patchcore/all_fields_eq/metrics.json ]; then
  echo "== Field-aware PatchCore: done, skipped"
else
  echo "== Field-aware PatchCore"
  python -m src.models.field_patchcore --name all_fields_eq 2>&1 | tee results/logs/field_patchcore_eq.log
fi

echo "== Product artifact (esp_id)"
python -m src.models.export_field_patchcore --doc-types esp_id 2>&1 | tee results/logs/export_eq.log

echo "== Summary"
python -m src.evaluation.summarize_rerun | tee results/logs/summary_equal.md
