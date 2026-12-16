"""Threshold-dependent results next to AUROC, from the saved scores (no model is run).

For every model and attack type: ROC-AUC, PR-AUC (average precision), EER, and at the threshold the
model was evaluated with: forged images caught, genuine images rejected (counts), APCER, BPCER, F1.
- SIDTD: field-aware PatchCore (results/field_patchcore/all_fields_eq), threshold on validation genuine.
- FantasyID: field-aware PatchCore, supervised baseline and hybrid for seeds 42, 43, 44
  (results/fantasyid/hybrid/scores_s<seed>.csv), each at its own threshold.
The genuine set of a FantasyID attack is the genuine captures of the templates that attack occurs in.
Writes results/operating_points.csv and prints Markdown tables. --hybrid-run hybrid_equal_384x576 computes only the
FantasyID rows, at that resolution, written to results/operating_points_<hybrid-run>.csv.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[2]
SEEDS = [42, 43, 44]
ATTACKS = ["digital_1", "digital_2", "digital_3", "facedancer", "textdiffuserft_bfei"]


def eer(labels, scores) -> float:
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1 - tpr
    i = int(np.argmin(np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2)


def row(dataset: str, model: str, seed, attack: str, labels, scores, thresholds) -> dict:
    labels, scores, thresholds = np.asarray(labels), np.asarray(scores, dtype=float), np.asarray(thresholds, dtype=float)
    flagged = scores >= thresholds
    forged, genuine = labels == 1, labels == 0
    tp, fn = int((flagged & forged).sum()), int((~flagged & forged).sum())
    fp = int((flagged & genuine).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"dataset": dataset, "model": model, "seed": seed, "attack": attack,
            "roc_auc": round(roc_auc_score(labels, scores), 3),
            "pr_auc": round(average_precision_score(labels, scores), 3),
            "eer": round(eer(labels, scores), 3),
            "caught": tp, "n_forged": int(forged.sum()), "rejected_genuine": fp, "n_genuine": int(genuine.sum()),
            "apcer": round(fn / forged.sum(), 3), "bpcer": round(fp / genuine.sum(), 3),
            "f1": round(2 * precision * recall / (precision + recall), 3) if precision + recall else 0.0}


def add_sidtd(rows: list) -> None:
    sidtd_dir = ROOT / "results" / "field_patchcore" / "all_fields_eq"
    sidtd = pd.read_csv(sidtd_dir / "test_scores.csv", keep_default_na=False)
    threshold = json.loads((sidtd_dir / "metrics.json").read_text())["threshold"]
    for forgery_type in ["Inpaint_and_Rewrite", "Crop_and_Replace"]:
        subset = sidtd[(sidtd["label"] == 0) | (sidtd["forgery_type"] == forgery_type)]
        rows.append(row("SIDTD", "field_aware", "-", forgery_type, subset["label"], subset["score"],
                        np.full(len(subset), threshold)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hybrid-run", default="hybrid", help="results/fantasyid/<run>/scores_s<seed>.csv")
    args = parser.parse_args()
    rows = []
    if args.hybrid_run == "hybrid":
        add_sidtd(rows)
    for seed in SEEDS:
        scores = pd.read_csv(ROOT / "results" / "fantasyid" / args.hybrid_run / f"scores_s{seed}.csv",
                             keep_default_na=False)
        for attack in ATTACKS:
            forged = scores[scores["attack"] == attack]
            subset = pd.concat([scores[(scores["label"] == 0) & scores["template"].isin(forged["template"].unique())],
                                forged])
            models = [("supervised", "logit", "supervised_threshold"), ("hybrid", "hybrid", "hybrid_threshold")]
            if seed == SEEDS[0]:
                models.insert(0, ("field_aware", "score", "threshold"))
            for name, column, threshold_column in models:
                rows.append(row("FantasyID", name, "-" if name == "field_aware" else seed, attack,
                                subset["label"], subset[column], subset[threshold_column]))

    table = pd.DataFrame(rows)
    name = "operating_points.csv" if args.hybrid_run == "hybrid" else f"operating_points_{args.hybrid_run}.csv"
    table.to_csv(ROOT / "results" / name, index=False)
    print("| Dataset | Model | Seed | Attack | ROC-AUC | PR-AUC | EER | Caught / forged | Rejected / genuine | F1 |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in table.itertuples():
        print(f"| {r.dataset} | {r.model} | {r.seed} | {r.attack} | {r.roc_auc:.3f} | {r.pr_auc:.3f} | {r.eer:.3f} "
              f"| {r.caught} / {r.n_forged} | {r.rejected_genuine} / {r.n_genuine} | {r.f1:.3f} |")


if __name__ == "__main__":
    main()
