#!/usr/bin/env bash
# TruFor on FantasyID on a Kaggle GPU (docs/decisions.md, 2026-12-16): on the Mac, one full-resolution image
# took about 23 minutes. Run one condition per Kaggle session (each fits in the 12-hour limit):
#   !git clone https://github.com/sahradede/ID-Forgery-Anomaly-Detection.git repo
#   !cd repo && bash scripts/kaggle_trufor.sh equal      (then, in a second session: raw)
# The scores end up in /kaggle/working/trufor_<condition>_scores.csv.
set -euo pipefail
JPEG=${1:?usage: kaggle_trufor.sh equal|raw}
pip install -q timm yacs
mkdir -p data/fantasyid
if [ ! -d data/fantasyid/FantasyID ]; then
  curl -L -C - --retry 10 --retry-delay 5 -o data/fantasyid/FantasyID.tgz \
    "https://zenodo.org/records/17063366/files/FantasyID.tgz?download=1"
  tar xzf data/fantasyid/FantasyID.tgz -C data/fantasyid && rm data/fantasyid/FantasyID.tgz
fi
if [ "$JPEG" = equal ]; then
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
python -m src.baselines.trufor_fantasyid --jpeg "$JPEG" --device cuda
cp "results/fantasyid/trufor/$JPEG/scores.csv" "/kaggle/working/trufor_${JPEG}_scores.csv"
echo "== Done: /kaggle/working/trufor_${JPEG}_scores.csv"
