# ID Forgery Anomaly Detection

Forgery detection on images of identity documents. The system is a hybrid of three sources:

- **Field-aware PatchCore**, fitted on genuine documents only. Patch distances are read inside each field (name, date, portrait, ...) and standardised per field, and the field with the highest score is suggested for inspection.
- **EfficientNet-B0**, trained on genuine documents and on two attack types.
- **TruFor**, the published general-purpose forgery detector, as a third source.

The document score is the largest of the three standardised scores, with a threshold set on genuine documents. Standard PatchCore, PaDiM, TruFor alone and the two-arm hybrid are the comparisons. The web demo uses the field-aware model alone.

On FantasyID (five-fold, grouped by card) the three-source hybrid reaches an AUROC of 0.972 and catches 91.8% of 2,351 attacks at 98.0% precision and 4.7% false alarms: 97.2% of the attacks that include text changes, 12.7% of the face-only swaps. The combination rule was written after the results of each source were known, so it still needs a test on new data. All results and limitations are in `docs/results.md`, design decisions with their dates in `docs/decisions.md`.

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
bash scripts/setup_demo.sh   # once: fetches a small part of IDNet and fits the demo models
bash scripts/run_demo.sh     # opens http://127.0.0.1:8000
```
The example cards come from IDNet, a public set of synthetic identity documents. They show how the
method behaves and are not used for any reported result.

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
