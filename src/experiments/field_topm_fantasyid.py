"""Field-aware PatchCore on FantasyID with the m largest patch distances averaged per field.

Rule in docs/decisions.md (2026-12-26, "Top-m with the four-fold memory"). Identical to
src/models/field_patchcore_fantasyid.py at 384x576 (memory of four genuine folds, nearest-neighbour
distance k = 1, leave-one-card-out field statistics); only the field score changes, from the largest
patch distance in the box (m = 1, the current model) to the mean of the m largest (capped at the number
of cells in the box). All settings are computed from the same distance maps in one pass, so m = 1 must
reproduce the reported run; the largest score difference is printed for every template and the run stops
if it exceeds MAX_DIFFERENCE.
Writes results/fantasyid/field_patchcore/equal_384x576_m<m>/ in the layout the hybrid model reads.
Safe to restart: finished templates are skipped.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch

from src.data.datasets import FANTASY_JPEG_DIRS
from src.data.fantasyid_protocol import N_FOLDS, fantasyid_eval_index, read_regions, union_layout
from src.evaluation.metrics import threshold_for_bpcer
from src.models.field_patchcore import nn_maps, to_map_boxes
from src.models.field_patchcore_fantasyid import ROOT, extract_half
from src.models.patchcore import PatchFeatures

TOP_M = (1, 5, 9)
SIZE = (384, 576)
BASE = ROOT / "results" / "fantasyid" / "field_patchcore"
REPORTED = BASE / "equal_384x576"
MAX_DIFFERENCE = 0.05  # in z-score units; numerical noise is far below this


def run_dir(m: int):
    return BASE / f"equal_384x576_m{m}"


def top_m_scores(maps: torch.Tensor, boxes: dict, m: int) -> np.ndarray:
    """Mean of the m largest patch distances inside each field box: (N, n_fields)."""
    columns = []
    for x0, y0, x1, y1 in boxes.values():
        cells = maps[:, y0:y1, x0:x1].flatten(1)
        columns.append(cells.topk(min(m, cells.shape[1]), dim=1).values.mean(dim=1))
    return torch.stack(columns, dim=1).numpy().astype(float)


@torch.no_grad()
def run_template(model, rows: pd.DataFrame, device, batch_size: int, workers: int) -> dict:
    """{m: (test scores, leave-one-card-out training scores)} of every fold model of one template."""
    rows = rows.reset_index(drop=True)
    features = extract_half(model, rows, FANTASY_JPEG_DIRS["equal"], device, batch_size, workers, SIZE)
    _, c, h, w = features.shape
    parts = {m: ([], []) for m in TOP_M}
    for fold in range(N_FOLDS):
        train = rows[(rows["label"] == 0) & (rows["fold"] >= 0) & (rows["fold"] != fold)]
        test = rows[rows["eval_fold"] == fold]
        if train.empty or test.empty:
            continue
        assert not set(train["card_id"]) & set(test["card_id"]), "a card is in both the memory and the test fold"
        train_feat = features[train.index].float()
        memory = train_feat.permute(0, 2, 3, 1).reshape(-1, c).to(device)
        card_codes = {card: i for i, card in enumerate(sorted(train["card_id"].unique()))}
        owners = [card_codes[card] for card in train["card_id"]]
        owner = torch.tensor(owners, device=device).repeat_interleave(h * w)
        boxes = to_map_boxes(union_layout(train["image_path"]), (1, 1), (h, w))
        fields = list(boxes)
        train_maps = nn_maps(train_feat, memory, owner, owners)
        test_maps = nn_maps(features[test.index].float(), memory)
        altered = [";".join(sorted(read_regions(p)[1])) for p in test["image_path"]]
        cells = {name: (x1 - x0) * (y1 - y0) for name, (x0, y0, x1, y1) in boxes.items()}

        for m, (test_parts, train_parts) in parts.items():
            train_fs = top_m_scores(train_maps, boxes, m)
            mu, sd = train_fs.mean(axis=0), train_fs.std(axis=0) + 1e-8
            train_part = train[["image_path", "card_id", "template", "device", "fold"]].copy()
            train_part["model_fold"] = fold
            train_part["score"] = ((train_fs - mu) / sd).max(axis=1)
            train_parts.append(train_part)

            z = (top_m_scores(test_maps, boxes, m) - mu) / sd
            part = test[["image_path", "card_id", "template", "attack", "device", "label", "fold", "eval_fold"]].copy()
            part["score"] = z.max(axis=1)
            part["threshold"] = threshold_for_bpcer(train_part["score"], bpcer=0.05)
            part["top_field"] = [fields[j] for j in z.argmax(axis=1)]
            part["altered_fields"] = altered
            part["smallest_field_cells"] = min(cells.values())
            test_parts.append(part)
        del memory, owner
    return {m: (pd.concat(a, ignore_index=True), pd.concat(b, ignore_index=True)) for m, (a, b) in parts.items()}


def check_reported(template: str, part: pd.DataFrame) -> None:
    """m = 1 is the current model, so it must give the reported scores."""
    path = REPORTED / "per_template" / f"{template}.csv"
    if not path.exists():
        raise SystemExit(f"{path} is missing: the reported 384x576 run is needed for the check")
    reported = pd.read_csv(path, keep_default_na=False).set_index("image_path")["score"]
    scores = part.set_index("image_path")["score"]
    assert set(scores.index) == set(reported.index), "different test images than in the reported run"
    difference = (scores - reported.loc[scores.index]).abs().max()
    print(f"{template}: {len(part)} test images, m = 1 against the reported run: largest difference {difference:.1e}",
          flush=True)
    if difference > MAX_DIFFERENCE:
        raise SystemExit("m = 1 does not reproduce the reported scores; stopping")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    index = fantasyid_eval_index()
    templates = sorted(index["template"].unique())
    model = PatchFeatures().to(device).eval()
    for template in templates:
        paths = {m: (run_dir(m) / "per_template" / f"{template}.csv",
                     run_dir(m) / "per_template" / f"{template}_train.csv") for m in TOP_M}
        if all(p.exists() for pair in paths.values() for p in pair):
            print(f"{template}: already done", flush=True)
            continue
        results = run_template(model, index[index["template"] == template], device, args.batch_size, args.workers)
        check_reported(template, results[1][0])
        for m, (test_path, train_path) in paths.items():
            test_path.parent.mkdir(parents=True, exist_ok=True)
            results[m][0].to_csv(test_path, index=False)
            results[m][1].to_csv(train_path, index=False)
    for m in TOP_M:
        parts = [pd.read_csv(run_dir(m) / "per_template" / f"{t}.csv", keep_default_na=False) for t in templates]
        scores = pd.concat(parts, ignore_index=True)
        assert scores["image_path"].is_unique and len(scores) == len(index), "an image is missing or scored twice"
        scores.to_csv(run_dir(m) / "test_scores.csv", index=False)


if __name__ == "__main__":
    main()
