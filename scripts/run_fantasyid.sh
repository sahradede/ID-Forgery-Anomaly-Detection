#!/usr/bin/env bash
# FantasyID experiments with the frozen methods (pre-registered in docs/decisions.md, 2026-11-29).
# Stage 1: equalized images, fingerprint control, field-aware PatchCore (equal and original files).
# Stage 2: supervised baseline (5 folds) and the comparison. Run it only after reading the
#          fingerprint control result, as the decision log says.
# Safe to restart: finished templates and folds are skipped, an interrupted fold resumes.
# Usage (project root):  caffeinate -i bash scripts/run_fantasyid.sh 1     (then ... 2)
set -euo pipefail
export PYTORCH_ENABLE_MPS_FALLBACK=1
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
mkdir -p results/logs
stage="${1:-1}"

if [ "$stage" = "1" ]; then
  echo "== Equalized image copy"
  python -m src.data.normalize_jpeg_fantasyid

  if [ -f results/fantasyid/fingerprint_control/metrics.json ]; then
    echo "== Fingerprint control: done, skipped"
  else
    echo "== Fingerprint control (digital_1/2 outside the altered fields)"
    python -m src.experiments.fantasyid_fingerprint_control 2>&1 | tee results/logs/fantasyid_fingerprint_control.log
  fi

  echo "== Field-aware PatchCore (equal compression)"
  python -m src.models.field_patchcore_fantasyid --jpeg equal 2>&1 | tee results/logs/fantasyid_field_equal.log

  echo "== Shortcut check: field-aware PatchCore on the original files"
  python -m src.models.field_patchcore_fantasyid --jpeg raw 2>&1 | tee results/logs/fantasyid_field_raw.log

  echo "== Stage 1 done. Send the fingerprint control result before running stage 2."
elif [ "$stage" = "2" ]; then
  echo "== Supervised baseline, 5 folds (equal compression, transplanted training attacks)"
  python -m src.models.baseline_fantasyid --jpeg equal --train-attacks transplanted 2>&1 | tee results/logs/fantasyid_baseline_equal.log

  echo "== Comparison"
  python -m src.evaluation.summarize_fantasyid --jpeg equal --train-attacks transplanted | tee results/logs/fantasyid_summary_equal.md
else
  echo "Usage: bash scripts/run_fantasyid.sh 1|2" && exit 1
fi
