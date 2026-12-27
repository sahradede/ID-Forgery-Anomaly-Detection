#!/usr/bin/env bash
# Start the web demo and open it in the browser. Stop with Ctrl+C.
# Usage (project root):  bash scripts/run_demo.sh
set -euo pipefail
export PYTORCH_ENABLE_MPS_FALLBACK=1
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
(for _ in $(seq 120); do
   if curl -s http://127.0.0.1:8000/api/doc-types > /dev/null; then
     if command -v open > /dev/null; then open http://127.0.0.1:8000; fi
     break
   fi
   sleep 1
 done) &
echo "Demo: http://127.0.0.1:8000 (stop with Ctrl+C)"
exec python -m uvicorn app.main:app --port 8000 --log-level warning
