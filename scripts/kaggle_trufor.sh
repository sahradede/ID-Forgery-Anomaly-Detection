#!/usr/bin/env bash
# TruFor on FantasyID on a Kaggle GPU (docs/decisions.md, 2026-12-16): on the Mac, one full-resolution image
# took about 23 minutes. On a "GPU T4 x2" session, "both" runs the two conditions side by side, one per GPU:
#   !git clone https://github.com/sahradede/ID-Forgery-Anomaly-Detection.git repo
#   !cd repo && bash scripts/kaggle_trufor.sh both        (or: equal, raw)
# The scores end up in /kaggle/working/trufor_<condition>_scores.csv.
set -euo pipefail
JPEG=${1:?usage: kaggle_trufor.sh equal|raw|both}
pip install -q timm yacs
mkdir -p data/fantasyid
if [ ! -d data/fantasyid/FantasyID ]; then
  TGZ=data/fantasyid/FantasyID.tgz
  EXPECTED=5a6e608762f640db026ac122b4400a72   # Zenodo record 17063366, file FantasyID.tgz
  for attempt in $(seq 1 10); do
    curl -fL -C - --retry 5 --retry-delay 10 -o "$TGZ" \
      "https://zenodo.org/api/records/17063366/files/FantasyID.tgz/content" || sleep 30
    [ "$(md5sum "$TGZ" 2>/dev/null | cut -d' ' -f1)" = "$EXPECTED" ] && break
    echo "== download attempt $attempt incomplete: $(du -h "$TGZ" 2>/dev/null | cut -f1)"
  done
  [ "$(md5sum "$TGZ" | cut -d' ' -f1)" = "$EXPECTED" ] || { echo "FantasyID.tgz checksum mismatch"; exit 1; }
  tar xzf "$TGZ" -C data/fantasyid
  rm "$TGZ"
fi
if [ "$JPEG" != raw ]; then
  python -m src.data.normalize_jpeg_fantasyid
  python - <<'PY'
# the equalized images must be byte-identical to the ones the other models were evaluated on
import hashlib, pandas as pd
ref = pd.read_csv("splits/fantasyid_eq_md5.csv")
same = sum(hashlib.md5(open(f"data/fantasyid_eq/{p}", "rb").read()).hexdigest() == m
           for p, m in zip(ref.image_path, ref.md5))
print(f"== {same} of {len(ref)} equalized images identical to the Mac copies")
PY
fi
bash scripts/setup_trufor.sh
run() {  # condition, GPU
  CUDA_VISIBLE_DEVICES=$2 python -m src.baselines.trufor_fantasyid --jpeg "$1" --device cuda 2>&1 | tee "trufor_$1.log"
  cp "results/fantasyid/trufor/$1/scores.csv" "/kaggle/working/trufor_$1_scores.csv"
}
if [ "$JPEG" = both ]; then
  run equal 0 > /dev/null & run raw 1 > /dev/null &
  while [ "$(jobs -r | wc -l)" -gt 0 ]; do sleep 300; tail -qn1 trufor_equal.log trufor_raw.log; done
  wait
else
  run "$JPEG" 0
fi
ls -l /kaggle/working/trufor_*_scores.csv
echo "== Done"
