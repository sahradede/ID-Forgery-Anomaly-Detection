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
Needs the SIDTD templates and FantasyID in `data/` (see `docs/data.md`).
```bash
bash scripts/setup_demo.sh   # once: builds the demo cards and fits their model
bash scripts/run_demo.sh     # opens http://127.0.0.1:8000
```
The demo cards belong to an invented country and are simulated (`src/demo`). They show how the method
behaves and are not used for any reported result.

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

### FantasyID five-fold evaluation

After the FantasyID setup above, run `bash scripts/run_fantasyid_cv.sh` from
the project root. This rebuilds the per-fold distance cache, selects one
setting per outer split using a rotating inner validation fold, and scores
each card exactly once in the outer test. Leave several GB free for temporary
features and distances. The cache in `results/cache/fantasyid_cv/` is disposable.
The script regenerates it before each run. Keep the indexed rows unchanged
between stages because cache arrays use row positions within each template.

See `results/hpo/fantasyid_cv/` for the five validation grids, selected
settings, test predictions, `metrics.csv` and paired intervals in `paired.csv`.
Scope `pooled` includes all five folds. Scope `new` excludes the original pilot
fold. The five numbered scopes are individual outer folds. Run
`python -m src.evaluation.fantasyid_cv` to recheck saved predictions with the
original data and annotations. The web demo is unaffected.

### Selected setting on FantasyID

`bash scripts/run_topm.sh` compares m = 1, 5 and 9 (k = 1, four-fold memory) under the
reported five-fold protocol; m = 9 was selected. The memory and thresholds use genuine
documents only, while the input resolution and m were selected on labelled digital_1 and
digital_2 forgeries. Results: `docs/results.md`, "Top-m with the four-fold memory".
