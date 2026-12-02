#!/usr/bin/env bash
# Hybrid model and one-class baselines without fields (design in docs/decisions.md, 2026-12-02).
# 1. field-aware PatchCore on FantasyID again with the frozen settings, saving its leave-one-card-out
#    training scores and the plain PatchCore score (about 40 minutes);
# 2. logits of the trained supervised models (seeds 42, 43, 44; no training, a few minutes);
# 3. hybrid evaluation; 4. PaDiM on SIDTD and FantasyID.
# Safe to restart: finished templates, folds and seeds are skipped.
# Usage (project root):  caffeinate -i bash scripts/run_hybrid_padim.sh
set -uo pipefail
export PYTORCH_ENABLE_MPS_FALLBACK=1
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
mkdir -p results/logs
python -m src.models.field_patchcore_fantasyid --jpeg equal --name equal_loo 2>&1 | tee results/logs/fantasyid_field_equal_loo.log
python -m src.models.baseline_fantasyid_logits 2>&1 | tee results/logs/fantasyid_baseline_logits.log
python -m src.models.hybrid_fantasyid 2>&1 | tee results/logs/fantasyid_hybrid.md
python -m src.models.padim --dataset both 2>&1 | tee results/logs/padim.log
echo "== Done"
