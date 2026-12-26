#!/usr/bin/env bash
set -euo pipefail
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
mkdir -p results/logs
python -Bu -m unittest discover -s tests -v 2>&1 | tee results/logs/fantasyid_cv_tests.log
python -Bu -m src.experiments.fantasyid_cv_cache 2>&1 | tee results/logs/fantasyid_cv_cache.log
python -Bu -m src.experiments.fantasyid_cv 2>&1 | tee results/logs/fantasyid_cv.log
python -Bu -m src.evaluation.fantasyid_cv 2>&1 | tee results/logs/fantasyid_cv_check.log
