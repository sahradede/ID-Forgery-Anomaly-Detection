#!/usr/bin/env bash
# Top-m experiment (docs/decisions.md, 2026-12-26): field-aware PatchCore on FantasyID at 384x576 with the
# four-fold memory and m = 1, 5, 9. If the rule selects a new m, the hybrid and its thresholds are recomputed.
# Safe to restart: finished templates are skipped.
# Usage (project root):  caffeinate -i bash scripts/run_topm.sh
set -euo pipefail
export PYTORCH_ENABLE_MPS_FALLBACK=1
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
mkdir -p results/logs
python -m unittest discover -s tests 2>&1 | tee results/logs/topm_tests.log
python -m src.experiments.field_topm_fantasyid 2>&1 | tee -a results/logs/fantasyid_topm.log
python -m src.evaluation.topm_selection 2>&1 | tee results/logs/fantasyid_topm_selection.md
M=$(python -c "import json; print(json.load(open('results/fantasyid/topm_selection.json'))['selected_m'])")
if [ "$M" != "1" ]; then
  RUN="equal_384x576_m$M"
  python -m src.models.hybrid_fantasyid --field-run "$RUN" 2>&1 | tee "results/logs/fantasyid_hybrid_$RUN.md"
  python -m src.evaluation.threshold_calibration --run "hybrid_$RUN" 2>&1 | tee "results/logs/threshold_calibration_$RUN.md"
  python -m src.evaluation.operating_points --hybrid-run "hybrid_$RUN" 2>&1 | tee "results/logs/operating_points_$RUN.md"
fi
echo "== Done $(date +%H:%M)"
