# ID Forgery Anomaly Detection

Forgery detection on smartphone-captured identity documents using anomaly detection models trained only on genuine documents.

## Datasets
- SIDTD: https://tc11.cvc.uab.es/datasets/SIDTD_1
- FantasyID: https://zenodo.org/records/17063366

See `docs/data.md` for download details.

## Environment
- Python 3.11 (uv), PyTorch, anomalib
- Developed on Apple Silicon (MPS)

## Setup
```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt
```

## Web demo
```bash
uv pip install fastapi uvicorn python-multipart
python -m src.models.export_field_patchcore --doc-types esp_id   # writes results/artifacts/field_patchcore/esp_id.pt
uvicorn app.main:app --reload
```
Open http://127.0.0.1:8000, choose the document type, upload a flat, cropped image of the document.

## Field-aware PatchCore hyperparameter search

Use the tracked splits, original annotations and images from `docs/data.md`.
Prepare the equalized copies once if they are missing. The first run also needs
the torchvision WideResNet-50-2 weights in the local cache or a connection to download them.

```bash
source .venv/bin/activate
python -m src.data.normalize_jpeg                 # data/sidtd_q75x2
python -m src.data.normalize_jpeg_fantasyid       # data/fantasyid_eq
python -m unittest discover -s tests -v
bash scripts/run_field_hpo.sh                     # or append sidtd or fantasyid
```

The CPU runner overwrites its experiment CSVs and logs in `results/hpo/` and
`results/logs/`. It leaves the demo weights and thresholds unchanged. Check
`grid.csv` for validation rankings, `selection.json` for the chosen pair and
`test.csv` for the comparison against k=1, m=1. See the 2026-12-26 entries in
`docs/decisions.md` and `docs/results.md` for the protocol and limitations.
