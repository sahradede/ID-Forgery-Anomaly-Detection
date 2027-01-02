#!/usr/bin/env bash
# Boxes or standardisation? (docs/decisions.md, 2027-01-02). Safe to restart: finished templates are skipped.
# Usage (project root):  caffeinate -i bash scripts/run_box_ablation.sh
set -euo pipefail
export PYTORCH_ENABLE_MPS_FALLBACK=1
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
mkdir -p results/logs
python -m src.experiments.box_ablation_fantasyid 2>&1 | tee results/logs/fantasyid_box_ablation.log
# processing time of one image on this computer
python -m src.evaluation.latency 2>&1 | tee results/logs/latency.log
echo "== Done $(date +%H:%M)"
