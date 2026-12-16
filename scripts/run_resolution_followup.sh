#!/usr/bin/env bash
# Follow-up of the resolution experiment (docs/decisions.md, 2026-12-15): 384x576 was selected, so the hybrid
# and the ablations are rerun at that resolution with the same rules. Only PaDiM needs the GPU; the hybrid,
# the ablation table and the operating points are computed from saved scores.
# Safe to restart: finished PaDiM templates are skipped.
# Usage (project root):  git pull && caffeinate -i bash scripts/run_resolution_followup.sh
set -euo pipefail
export PYTORCH_ENABLE_MPS_FALLBACK=1
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
mkdir -p results/logs
python -m src.models.padim --dataset fantasyid --size 384 576 --batch-size 4 \
  2>&1 | tee -a results/logs/padim_fantasyid_384x576.log
python -m src.models.hybrid_fantasyid --field-run equal_384x576 2>&1 | tee results/logs/fantasyid_hybrid_384x576.md
python -m src.evaluation.fantasyid_ablation --field-run equal_384x576 --padim-run fantasyid_384x576 \
  2>&1 | tee results/logs/fantasyid_ablation_384x576.md
python -m src.evaluation.operating_points --hybrid-run hybrid_equal_384x576 \
  2>&1 | tee results/logs/operating_points_384x576.md
echo "== Done $(date +%H:%M)"
