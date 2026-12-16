#!/usr/bin/env bash
# Re-export the FantasyID demo artifacts at 384x576 with the threshold set on unseen genuine captures
# (docs/decisions.md, 2026-12-16), then score the demo examples on the Desktop with them.
# Usage (project root):  git pull && bash scripts/export_demo_384.sh
set -euo pipefail
export PYTORCH_ENABLE_MPS_FALLBACK=1
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
mkdir -p results/logs
LOG=results/logs/export_demo_384.md
python -m src.models.export_field_patchcore --fantasyid portugal turkiye --workers 2 2>&1 | tee "$LOG"
DEMO="$HOME/Desktop/Demo Ornekleri"
if [ -d "$DEMO" ]; then
  python -m src.inference.score_folder "$DEMO/1_Ana_Demo_Portekiz" fantasyid_portugal 2>&1 | tee -a "$LOG"
  python -m src.inference.score_folder "$DEMO/4_Yedek_Turkce_Sablon" fantasyid_turkiye 2>&1 | tee -a "$LOG"
fi
echo "== Done $(date +%H:%M)"
