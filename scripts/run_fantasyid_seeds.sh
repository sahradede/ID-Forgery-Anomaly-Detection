#!/usr/bin/env bash
# Supervised FantasyID baseline with two more seeds (43, 44), same settings as seed 42,
# so that the FantasyID comparison rests on three seeds like the SIDTD reference results.
# Safe to restart: finished folds are skipped, an interrupted fold resumes.
# Usage (project root):  caffeinate -i bash scripts/run_fantasyid_seeds.sh
set -euo pipefail
export PYTORCH_ENABLE_MPS_FALLBACK=1
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
mkdir -p results/logs
for seed in 43 44; do
  echo "== Supervised baseline, seed $seed"
  python -m src.models.baseline_fantasyid --jpeg equal --train-attacks transplanted --seed "$seed" \
    2>&1 | tee -a "results/logs/fantasyid_baseline_equal_s$seed.log"
  python -m src.evaluation.summarize_fantasyid --jpeg equal --train-attacks transplanted --seed "$seed" \
    | tee "results/logs/fantasyid_summary_equal_s$seed.md"
  cp results/fantasyid/summary_equal_transplanted.json "results/fantasyid/summary_equal_transplanted_s$seed.json"
done
echo "== Done"
