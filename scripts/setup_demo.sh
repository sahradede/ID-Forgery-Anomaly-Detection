#!/usr/bin/env bash
# Prepare the web demo once: build the demo cards, fit their model, re-export the FantasyID demo model with
# the selected setting (m = 9). Afterwards start the demo with:  bash scripts/run_demo.sh
# Usage (project root):  bash scripts/setup_demo.sh
set -euo pipefail
export PYTORCH_ENABLE_MPS_FALLBACK=1
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
python -c "import fastapi, uvicorn, multipart" 2>/dev/null || uv pip install fastapi uvicorn python-multipart
mkdir -p results/logs
python -m src.demo.build 2>&1 | tee results/logs/demo_build.log
python -m src.models.export_field_patchcore --fantasyid portugal --workers 2 2>&1 | tee results/logs/demo_export.log
python -m src.demo.check 2>&1 | tee results/logs/demo_check.log
echo "== Ready. Start the demo with: bash scripts/run_demo.sh"
