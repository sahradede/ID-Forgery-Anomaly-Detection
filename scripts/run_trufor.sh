#!/usr/bin/env bash
# TruFor on FantasyID (docs/decisions.md, 2026-12-16): equalized images first, then the raw files, then the
# comparison. Safe to restart: scored images are skipped.
# Usage (project root):  git pull && bash scripts/setup_trufor.sh && caffeinate -i bash scripts/run_trufor.sh
set -euo pipefail
export PYTORCH_ENABLE_MPS_FALLBACK=1
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
mkdir -p results/logs
for JPEG in equal raw; do
  python -m src.baselines.trufor_fantasyid --jpeg "$JPEG" ${LIMIT:+--limit $LIMIT} 2>&1 | tee -a "results/logs/trufor_$JPEG.log"
done
[ -n "${LIMIT:-}" ] || python -m src.evaluation.trufor_fantasyid_eval 2>&1 | tee results/logs/trufor_comparison.md
echo "== Done $(date +%H:%M)"
