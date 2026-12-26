#!/usr/bin/env bash
# Run from the repo root. Inputs and selection rules in docs/decisions.md.
set -euo pipefail
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
mkdir -p results/logs
run_search() {
  python -Bu -m "src.experiments.${1}_hpo" 2>&1 | tee "results/logs/${1}_hpo.log"
  python -Bu -m src.evaluation.hpo_checks "$1" 2>&1 | tee "results/logs/${1}_hpo_check.log"
}
case "${1:-all}" in
  sidtd|fantasyid) run_search "$1" ;;
  all) run_search sidtd; run_search fantasyid ;;
  *) echo "Usage: bash scripts/run_field_hpo.sh [sidtd|fantasyid|all]" >&2; exit 2 ;;
esac
