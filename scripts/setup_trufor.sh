#!/usr/bin/env bash
# Get the TruFor code and released weights (non-commercial research licence, GRIP-UNINA) into external/TruFor.
# Usage (project root): bash scripts/setup_trufor.sh
set -euo pipefail
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
mkdir -p external
[ -d external/TruFor ] || git clone --depth 1 https://github.com/grip-unina/TruFor.git external/TruFor
DEST=external/TruFor/TruFor_train_test/pretrained_models
if [ ! -f "$DEST/trufor.pth.tar" ]; then
  ZIP=external/TruFor_weights.zip
  EXPECTED=7bee48f3476c75616c3c5721ab256ff8
  # the server is slow and drops connections: resume the partial file until it is complete
  for attempt in $(seq 1 30); do
    SUM=$( (md5 -q "$ZIP" 2>/dev/null || md5sum "$ZIP" 2>/dev/null | cut -d' ' -f1) || true)
    [ "$SUM" = "$EXPECTED" ] && break
    echo "== download attempt $attempt"
    curl -L -C - --retry 5 --retry-delay 5 -o "$ZIP" https://www.grip.unina.it/download/prog/TruFor/TruFor_weights.zip || sleep 5
  done
  SUM=$(md5 -q "$ZIP" 2>/dev/null || md5sum "$ZIP" | cut -d' ' -f1)
  if [ "$SUM" != "$EXPECTED" ]; then echo "MD5 mismatch ($SUM): run this script again"; exit 1; fi
  unzip -o -q "$ZIP" -d external/TruFor_weights
  find external/TruFor_weights -name "trufor.pth.tar" -exec cp {} "$DEST/trufor.pth.tar" \;
fi
ls -l "$DEST/trufor.pth.tar"
if command -v uv > /dev/null; then uv pip install -q timm yacs matplotlib; else pip install -q timm yacs matplotlib; fi
echo "== TruFor ready"
