"""Paired bootstrap of AUROC for two models scored on the same test images.

Each replicate scores the same images with both models, which gives a confidence interval for
the AUROC difference (model A minus model B).

Two resampling units:
- "group" (default): resample source-document groups (the `group` column of the split file).
  A genuine document and the forgeries derived from it are not independent observations,
  so whole groups are drawn with replacement. This is the correct unit for SIDTD.
- "image": resample genuine and forged images separately (stratified). Kept to reproduce the
  first analysis; it treats images as independent and gives intervals that are too narrow.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.metrics import auroc

ROOT = Path(__file__).resolve().parents[2]
TEST_TYPES = ["Inpaint_and_Rewrite", "Crop_and_Replace"]


def load_scores(path: Path, forgery_type: str) -> pd.DataFrame:
    """Genuine images plus the forgeries of one type, indexed by image path."""
    df = pd.read_csv(path)
    if "test_set" in df.columns:  # supervised baseline output
        df = df[df["test_set"] == forgery_type]
    else:  # anomaly model output
        df = df[(df["label"] == 0) | (df["forgery_type"] == forgery_type)]
    return df.set_index("image_path")[["label", "score"]]


def interval(values: np.ndarray) -> list[float]:
    return [round(float(np.percentile(values, 2.5)), 3), round(float(np.percentile(values, 97.5)), 3)]


def replicate_indices(labels: np.ndarray, groups: np.ndarray, unit: str, rng: np.random.Generator):
    """Indices of one bootstrap replicate."""
    if unit == "image":
        forged, genuine = np.where(labels == 1)[0], np.where(labels == 0)[0]
        return np.concatenate([rng.choice(forged, len(forged)), rng.choice(genuine, len(genuine))])
    unique = np.unique(groups)
    members = {g: np.where(groups == g)[0] for g in unique}
    drawn = rng.choice(unique, len(unique))
    return np.concatenate([members[g] for g in drawn])


def paired_bootstrap(a: pd.DataFrame, b: pd.DataFrame, groups: pd.Series | None = None,
                     unit: str = "group", n_boot: int = 2000, seed: int = 0) -> dict:
    joined = a.merge(b, left_index=True, right_index=True, suffixes=("_a", "_b"))
    assert (joined["label_a"] == joined["label_b"]).all(), "labels differ between the two score files"
    labels = joined["label_a"].to_numpy()
    sa, sb = joined["score_a"].to_numpy(), joined["score_b"].to_numpy()
    group_ids = None
    if unit == "group":
        group_ids = groups.reindex(joined.index).to_numpy()
        assert not pd.isna(group_ids).any(), "some test images have no group in the split file"

    rng = np.random.default_rng(seed)
    reps, skipped = [], 0
    while len(reps) < n_boot:
        idx = replicate_indices(labels, group_ids, unit, rng)
        if len(np.unique(labels[idx])) < 2:  # a replicate without one class has no AUROC
            skipped += 1
            continue
        reps.append((auroc(labels[idx], sa[idx]), auroc(labels[idx], sb[idx])))
    reps = np.array(reps)
    diff = reps[:, 0] - reps[:, 1]

    return {
        "unit": unit,
        "n_genuine": int((labels == 0).sum()), "n_forged": int((labels == 1).sum()),
        "n_groups": int(len(np.unique(group_ids))) if group_ids is not None else None,
        "auroc_a": round(auroc(labels, sa), 3), "ci_a": interval(reps[:, 0]),
        "auroc_b": round(auroc(labels, sb), 3), "ci_b": interval(reps[:, 1]),
        "diff_a_minus_b": round(auroc(labels, sa) - auroc(labels, sb), 3), "ci_diff": interval(diff),
        "share_of_replicates_with_diff_le_0": round(float((diff <= 0).mean()), 4),
        "skipped_replicates": skipped,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--a", type=Path, required=True, help="test_scores.csv of model A")
    parser.add_argument("--b", type=Path, required=True, help="test_scores.csv of model B")
    parser.add_argument("--unit", choices=["group", "image"], default="group")
    parser.add_argument("--split-file", type=Path, default=ROOT / "splits" / "sidtd_grouped.csv")
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()

    groups = pd.read_csv(args.split_file).set_index("image_path")["group"]
    results = {"a": str(args.a), "b": str(args.b)}
    for forgery_type in TEST_TYPES:
        results[forgery_type] = paired_bootstrap(load_scores(args.a, forgery_type), load_scores(args.b, forgery_type),
                                                 groups, args.unit, args.n_boot)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
