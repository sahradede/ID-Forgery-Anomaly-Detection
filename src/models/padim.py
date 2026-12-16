"""PaDiM baseline (Defard et al., 2021) for SIDTD and FantasyID, fitted on genuine documents only.

A second standard one-class method next to PatchCore, with no field information. To compare the
methods and not the backbones, it uses the same features as PatchCore here (WideResNet-50 layer2 +
layer3, 3x3 averaging, 256x384 input); as in PaDiM, 100 feature channels are kept at random
(fixed seed). Every feature-map position gets a Gaussian (mean and covariance + 0.01 I) from the
genuine training images; a patch's score is its Mahalanobis distance, an image's score the largest
patch score.
- SIDTD: one model per document type on the genuine training templates (data/sidtd_q75x2);
  threshold at BPCER 5% on the validation genuine templates; test on the grouped test split.
- FantasyID: one model per template and evaluation fold on the genuine captures of the other folds,
  as for field-aware PatchCore; threshold at BPCER 5% of leave-one-card-out training scores.
Outputs results/padim/{sidtd,fantasyid}/test_scores.csv and metrics.json. FantasyID at another input size
(--size H W, docs/decisions.md 2026-12-15 resolution rule) writes to results/padim/fantasyid_<H>x<W>.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.datasets import DEFAULT_SIZE, FANTASY_JPEG_DIRS, sidtd_dataset, sidtd_rows
from src.data.fantasyid_protocol import ATTACK_GROUPS, N_FOLDS, fantasyid_eval_index
from src.evaluation.metrics import auroc, pad_metrics, threshold_for_bpcer
from src.experiments.jpeg_control import group_bootstrap_auroc
from src.models.field_patchcore_fantasyid import extract_half
from src.models.patchcore import PatchFeatures, extract

ROOT = Path(__file__).resolve().parents[2]
N_CHANNELS = 100
EPS = 0.01


def channel_subset(n_total: int, seed: int = 0) -> torch.Tensor:
    return torch.randperm(n_total, generator=torch.Generator().manual_seed(seed))[:N_CHANNELS]


def fit(features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-position mean (P, C) and inverse covariance (P, C, C) of features (N, C, h, w)."""
    n, c, h, w = features.shape
    x = features.permute(2, 3, 0, 1).reshape(h * w, n, c).double()
    mean = x.mean(dim=1)
    centred = x - mean[:, None, :]
    cov = centred.transpose(1, 2) @ centred / max(n - 1, 1) + EPS * torch.eye(c, dtype=torch.float64)
    return mean.float(), torch.linalg.inv(cov).float()


def scores(features: torch.Tensor, mean: torch.Tensor, inv_cov: torch.Tensor) -> np.ndarray:
    """Largest Mahalanobis distance over positions for each image of features (N, C, h, w)."""
    n, c, h, w = features.shape
    x = features.permute(2, 3, 0, 1).reshape(h * w, n, c).float() - mean[:, None, :]
    d2 = torch.einsum("pnc,pcd,pnd->pn", x, inv_cov, x).clamp_min(0)
    return d2.sqrt().amax(dim=0).numpy()


def run_sidtd(model, device, args) -> dict:
    out = ROOT / "results" / "padim" / "sidtd"
    out.mkdir(parents=True, exist_ok=True)
    val_scores, parts, channels = [], [], None
    for doc_type in sorted(sidtd_rows("train")["doc_type"].unique()):
        train_ds = sidtd_dataset("train", doc_types=[doc_type], genuine_only=True, jpeg="equal")
        val_ds = sidtd_dataset("val", doc_types=[doc_type], genuine_only=True, jpeg="equal")
        test_ds = sidtd_dataset("test", doc_types=[doc_type], jpeg="equal")
        train = extract(model, train_ds, device, args.batch_size, args.workers)
        channels = channel_subset(train.shape[1]) if channels is None else channels
        mean, inv_cov = fit(train[:, channels])
        val_scores.append(scores(extract(model, val_ds, device, args.batch_size, args.workers)[:, channels],
                                 mean, inv_cov))
        test = test_ds.rows[["image_path", "label", "doc_type", "forgery_type"]].copy()
        test["score"] = scores(extract(model, test_ds, device, args.batch_size, args.workers)[:, channels],
                               mean, inv_cov)
        parts.append(test)
        print(f"{doc_type}: AUROC (all forgeries) {auroc(test['label'], test['score']):.3f}", flush=True)
    test = pd.concat(parts, ignore_index=True)
    split = pd.read_csv(ROOT / "splits" / "sidtd_grouped.csv").set_index("image_path")
    test["group"] = split.loc[test["image_path"], "group"].to_numpy()
    test.to_csv(out / "test_scores.csv", index=False)
    threshold = threshold_for_bpcer(np.concatenate(val_scores), bpcer=0.05)
    results = {"threshold": threshold, "test": {}}
    for forgery_type in ["Inpaint_and_Rewrite", "Crop_and_Replace"]:
        subset = test[(test["label"] == 0) | (test["forgery_type"] == forgery_type)]
        y, s = subset["label"].to_numpy(), subset["score"].to_numpy()
        results["test"][forgery_type] = {"auroc": round(auroc(y, s), 3),
                                         "auroc_ci": group_bootstrap_auroc(y, s, subset["group"].to_numpy()),
                                         **{k: round(v, 3) for k, v in pad_metrics(y, s, threshold).items()}}
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    return results


def run_fantasyid(model, device, args) -> dict:
    size = tuple(args.size)
    out = ROOT / "results" / "padim" / ("fantasyid" if size == DEFAULT_SIZE else f"fantasyid_{size[0]}x{size[1]}")
    (out / "per_template").mkdir(parents=True, exist_ok=True)
    index = fantasyid_eval_index()
    if args.templates:
        index = index[index["template"].isin(args.templates)]
    parts = []
    for template in sorted(index["template"].unique()):
        path = out / "per_template" / f"{template}.csv"
        if path.exists():
            parts.append(pd.read_csv(path, keep_default_na=False))
            continue
        rows = index[index["template"] == template].reset_index(drop=True)
        features = extract_half(model, rows, FANTASY_JPEG_DIRS["equal"], device, args.batch_size, args.workers, size)
        features = features[:, channel_subset(features.shape[1])].float()
        template_parts = []
        for fold in range(N_FOLDS):
            train = rows[(rows["label"] == 0) & (rows["fold"] >= 0) & (rows["fold"] != fold)]
            test = rows[rows["eval_fold"] == fold]
            if train.empty or test.empty:
                continue
            loo = []
            for card, own in train.groupby("card_id"):
                mean, inv_cov = fit(features[train.index.difference(own.index)])
                loo.append(scores(features[own.index], mean, inv_cov))
            mean, inv_cov = fit(features[train.index])
            part = test[["image_path", "card_id", "template", "attack", "device", "label", "fold", "eval_fold"]].copy()
            part["score"] = scores(features[test.index], mean, inv_cov)
            part["threshold"] = threshold_for_bpcer(np.concatenate(loo), bpcer=0.05)
            template_parts.append(part)
        part = pd.concat(template_parts, ignore_index=True)
        part.to_csv(path, index=False)
        parts.append(part)
        print(f"{template}: AUROC (all attacks) {auroc(part['label'], part['score']):.3f}", flush=True)
    test = pd.concat(parts, ignore_index=True)
    test.to_csv(out / "test_scores.csv", index=False)
    results = {}
    for attack, category in ATTACK_GROUPS.items():
        forged = test[test["attack"] == attack]
        if forged.empty:
            continue
        subset = pd.concat([test[(test["label"] == 0) & test["template"].isin(forged["template"].unique())], forged])
        y, s = subset["label"].to_numpy(), subset["score"].to_numpy()
        rejected = subset["score"] >= subset["threshold"]
        results[attack] = {"category": category, "auroc": round(auroc(y, s), 3),
                           "auroc_ci": group_bootstrap_auroc(y, s, subset["card_id"].to_numpy()),
                           "apcer": round(float((~rejected[subset["label"] == 1]).mean()), 3),
                           "bpcer": round(float(rejected[subset["label"] == 0].mean()), 3)}
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=["sidtd", "fantasyid", "both"], default="both")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--templates", nargs="+", default=None, help="FantasyID: default all (smoke tests only)")
    parser.add_argument("--size", type=int, nargs=2, default=list(DEFAULT_SIZE), metavar=("H", "W"),
                        help="FantasyID input size (SIDTD always uses the default)")
    args = parser.parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = PatchFeatures().to(device).eval()
    results = {}
    if args.dataset in ("sidtd", "both"):
        results["sidtd"] = run_sidtd(model, device, args)
    if args.dataset in ("fantasyid", "both"):
        results["fantasyid"] = run_fantasyid(model, device, args)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
