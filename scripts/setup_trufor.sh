#!/usr/bin/env bash
# Get the TruFor code and released weights (non-commercial research licence, GRIP-UNINA) into external/TruFor.
# Usage (project root): bash scripts/setup_trufor.sh
set -euo pipefail
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
mkdir -p external
[ -d external/TruFor ] || git clone --depth 1 https://github.com/grip-unina/TruFor.git external/TruFor
DEST=external/TruFor/TruFor_train_test/pretrained_models
if [ ! -f "$DEST/trufor.pth.tar" ]; then
  curl -L -o external/TruFor_weights.zip https://www.grip.unina.it/download/prog/TruFor/TruFor_weights.zip
  echo "MD5 (expected 7bee48f3476c75616c3c5721ab256ff8):"; md5 -q external/TruFor_weights.zip 2>/dev/null || md5sum external/TruFor_weights.zip
  unzip -o -q external/TruFor_weights.zip -d external/TruFor_weights
  find external/TruFor_weights -name "trufor.pth.tar" -exec cp {} "$DEST/trufor.pth.tar" \;
fi
ls -l "$DEST/trufor.pth.tar"
if command -v uv > /dev/null; then uv pip install -q timm yacs matplotlib; else pip install -q timm yacs matplotlib; fi
echo "== TruFor ready"
