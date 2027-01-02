"""Where does the gain of field-aware PatchCore come from: the boxes or the standardisation? (docs/decisions.md, 2027-01-02)

Four scores are read from the same patch-distance maps, so memory bank, features and folds are identical:

| | raw distance | standardised on genuine training documents |
| --- | --- | --- |
| whole image | plain (standard PatchCore) | position (each map position by its own mean and SD) |
| inside the field boxes | boxed (largest distance in any box) | field (field-aware PatchCore) |

Setting: the frozen one (256 x 384, k = 1, m = 1). Mean and SD come from the leave-one-card-out distances of the
training documents. Writes results/fantasyid/box_ablation/, one file per template, so an interrupted run continues.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch

from src.data.datasets import DEFAULT_SIZE, FANTASY_JPEG_DIRS, ROOT
from src.data.fantasyid_protocol import ATTACK_GROUPS, N_FOLDS, fantasyid_eval_index, union_layout
from src.evaluation.bootstrap import paired_bootstrap
from src.evaluation.metrics import auroc
from src.models.field_patchcore import field_scores, nn_maps, to_map_boxes
from src.models.field_patchcore_fantasyid import extract_half
from src.models.patchcore import PatchFeatures

SCORES = ["plain", "position", "boxed", "field"]
PAIRS = [("boxed", "plain"), ("position", "plain"), ("field", "boxed"), ("field", "position"), ("field", "plain")]


def four_scores(test_maps: torch.Tensor, train_maps: torch.Tensor, boxes: dict) -> dict[str, np.ndarray]:
    """Document scores from distance maps (N, h, w); train_maps are leave-one-card-out."""
    train_fields, test_fields = field_scores(train_maps, boxes), field_scores(test_maps, boxes)
    field_z = (test_fields - train_fields.mean(axis=0)) / (train_fields.std(axis=0) + 1e-8)
    position_z = (test_maps - train_maps.mean(dim=0)) / (train_maps.std(dim=0, unbiased=False) + 1e-8)
    return {"plain": test_maps.amax(dim=(1, 2)).numpy(), "position": position_z.amax(dim=(1, 2)).numpy(),
            "boxed": test_fields.max(axis=1), "field": field_z.max(axis=1)}


def run_template(model, rows: pd.DataFrame, root, device, args) -> pd.DataFrame:
    rows = rows.reset_index(drop=True)
    features = extract_half(model, rows, root, device, args.batch_size, args.workers, DEFAULT_SIZE)
    _, c, h, w = features.shape
    out = []
    for fold in range(N_FOLDS):
        train = rows[(rows["label"] == 0) & (rows["fold"] >= 0) & (rows["fold"] != fold)]
        test = rows[rows["eval_fold"] == fold]
        if train.empty or test.empty:
            continue
        train_features = features[train.index].float()
        memory = train_features.permute(0, 2, 3, 1).reshape(-1, c).to(device)
        codes = {card: i for i, card in enumerate(sorted(train["card_id"].unique()))}
        owners = [codes[card] for card in train["card_id"]]
        owner = torch.tensor(owners, device=device).repeat_interleave(h * w)
        boxes = to_map_boxes(union_layout(train["image_path"]), (1, 1), (h, w))
        part = test[["image_path", "card_id", "template", "attack", "label", "eval_fold"]].copy()
        scores = four_scores(nn_maps(features[test.index].float(), memory),
                             nn_maps(train_features, memory, owner, owners), boxes)
        for name, values in scores.items():
            part[name] = values
        covered = np.zeros((h, w), bool)
        for x0, y0, x1, y1 in boxes.values():
            covered[y0:y1, x0:x1] = True
        part["box_share"] = covered.mean()
        out.append(part)
        del memory, owner
    return pd.concat(out, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out_dir = ROOT / "results" / "fantasyid" / "box_ablation"
    (out_dir / "per_template").mkdir(parents=True, exist_ok=True)
    index, model, parts = fantasyid_eval_index(), None, []
    for template, rows in index.groupby("template"):
        path = out_dir / "per_template" / f"{template}.csv"
        if not path.exists():
            model = model or PatchFeatures().to(device).eval()
            run_template(model, rows, FANTASY_JPEG_DIRS["equal"], device, args).to_csv(path, index=False)
        parts.append(pd.read_csv(path, keep_default_na=False))
        print(f"{template}: {len(parts[-1])} test images", flush=True)
    scores = pd.concat(parts, ignore_index=True)
    scores.to_csv(out_dir / "scores.csv", index=False)

    earlier = ROOT / "results" / "fantasyid" / "field_patchcore" / "equal_loo" / "test_scores.csv"
    if earlier.exists():
        old = pd.read_csv(earlier, keep_default_na=False).set_index("image_path").loc[scores["image_path"]]
        print(f"largest difference to the reported scores: field {np.abs(old['score'].to_numpy() - scores['field']).max():.2e}, "
              f"plain {np.abs(old['plain_score'].to_numpy() - scores['plain']).max():.2e}")
    print(f"share of the image covered by the boxes: {scores['box_share'].mean():.1%}\n")
    results = {"box_share": float(scores["box_share"].mean()), "attacks": {}}
    print("| Attack | " + " | ".join(SCORES) + " | " + " | ".join(f"{a} - {b}" for a, b in PAIRS) + " |")
    print("| --- |" + " --- |" * (len(SCORES) + len(PAIRS)))
    for attack in ATTACK_GROUPS:
        forged = scores[scores["attack"] == attack]
        rows = pd.concat([scores[(scores["label"] == 0) & scores["template"].isin(forged["template"].unique())], forged])
        entry = {name: float(auroc(rows["label"], rows[name])) for name in SCORES}
        for a, b in PAIRS:
            indexed = rows.set_index("image_path")
            r = paired_bootstrap(indexed[["label"]].assign(score=indexed[a]), indexed[["label"]].assign(score=indexed[b]),
                                 indexed["card_id"])
            entry[f"{a} - {b}"] = [entry[a] - entry[b], *r["ci_diff"]]
        results["attacks"][attack] = entry
        print(f"| {attack} | " + " | ".join(f"{entry[n]:.3f}" for n in SCORES) + " | " + " | ".join(
            f"{entry[f'{a} - {b}'][0]:+.3f} [{entry[f'{a} - {b}'][1]:+.3f}, {entry[f'{a} - {b}'][2]:+.3f}]" for a, b in PAIRS) + " |")
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2))
