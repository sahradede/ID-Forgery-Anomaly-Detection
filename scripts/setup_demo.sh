#!/usr/bin/env bash
# Prepare the web demo once: fetch about 40 MB of IDNet from Zenodo and fit the demo model on its genuine cards.
# Afterwards start the demo with:  bash scripts/run_demo.sh
# Usage (project root):  bash scripts/setup_demo.sh
set -euo pipefail
export PYTORCH_ENABLE_MPS_FALLBACK=1
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
python -c "import fastapi, uvicorn, multipart" 2>/dev/null || uv pip install fastapi uvicorn python-multipart
mkdir -p results/logs
python -m src.demo.build 2>&1 | tee results/logs/demo_build.log
python -m src.demo.check 2>&1 | tee results/logs/demo_check.log
echo "== Ready. Start the demo with: bash scripts/run_demo.sh"
