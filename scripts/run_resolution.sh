#!/usr/bin/env bash
# Resolution experiment (docs/decisions.md, 2026-12-15): field-aware PatchCore on FantasyID at 384x576.
# Waits for a running fingerprint control to finish so that the two jobs do not share the GPU.
# Safe to restart: finished templates are skipped.
# Usage (project root):  git pull && caffeinate -i bash scripts/run_resolution.sh
set -uo pipefail
export PYTORCH_ENABLE_MPS_FALLBACK=1
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
mkdir -p results/logs
while pgrep -f "fantasyid_fingerprint_control" > /dev/null; do
  echo "$(date +%H:%M) waiting for the fingerprint control to finish"; sleep 300
done
python -m src.models.field_patchcore_fantasyid --jpeg equal --name equal_384x576 --size 384 576 --batch-size 4 \
  2>&1 | tee -a results/logs/fantasyid_field_384x576.log
python -m src.evaluation.resolution_selection 2>&1 | tee results/logs/fantasyid_resolution_selection.md
echo "== Done $(date +%H:%M)"
