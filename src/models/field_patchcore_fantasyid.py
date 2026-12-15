"""Field-aware PatchCore on FantasyID, with the method frozen as used on SIDTD.

Same model and settings as src/models/field_patchcore.py (WideResNet-50 layer2 + layer3 with 3x3
averaging, 256x384 input, full memory bank, union field boxes, per-field z-scores, document
score = maximum field z-score). Only what FantasyID requires differs:
- one model per template and evaluation fold, fitted on the genuine captures of the other folds;
- every card has three captures (two phones and a scanner), so the per-field statistics are
  computed leave-one-CARD-out: a training image is never matched with patches of its own card;
- field boxes come from the per-image annotations, normalized by image size;
- the threshold is set on the leave-one-card-out training scores (BPCER 5%), not on test data.
No setting is chosen from these test results.
The leave-one-card-out training scores are also saved (per_template/<template>_train.csv), with the
fold of the model they belong to; the hybrid model (src/models/hybrid_fantasyid.py) uses them.
For the ablation against plain PatchCore, the largest patch distance in the whole image (same memory
bank, no fields) is saved as plain_score, with its own leave-one-card-out threshold.
--size H W changes the input resolution (default 256 384, the frozen setting); the resolution
experiment of 2026-12-15 (docs/decisions.md) runs 384 576 with --name equal_384x576.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.datasets import DEFAULT_SIZE, FANTASY_JPEG_DIRS, IDDocumentDataset, default_transform
from src.data.fantasyid_protocol import ATTACK_GROUPS, N_FOLDS, fantasyid_eval_index, read_regions, union_layout
from src.evaluation.metrics import auroc, pad_metrics, threshold_for_bpcer
from src.models.field_patchcore import field_scores, nn_maps, to_map_boxes
from src.models.patchcore import PatchFeatures

ROOT = Path(__file__).resolve().parents[2]


@torch.no_grad()
def extract_half(model, rows: pd.DataFrame, root: Path, device, batch_size: int, workers: int,
                 size: tuple[int, int] = DEFAULT_SIZE) -> torch.Tensor:
    """Feature maps of all rows, stored on the CPU in float16: (N, C, h, w)."""
    loader = DataLoader(IDDocumentDataset(rows, root, default_transform(size)), batch_size=batch_size,
                        num_workers=workers)
    features, start = None, 0
    for batch in loader:  # filled in place: concatenating a list would need twice the memory
        f = model(batch["image"].to(device)).half().cpu()
        if features is None:
            features = torch.empty((len(rows), *f.shape[1:]), dtype=torch.float16)
        features[start:start + len(f)] = f
        start += len(f)
    return features


def run_template(model, rows: pd.DataFrame, root: Path, device, args) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Test scores and leave-one-card-out training scores of every fold model of one template."""
    rows = rows.reset_index(drop=True)
    features = extract_half(model, rows, root, device, args.batch_size, args.workers, tuple(args.size))
    _, c, h, w = features.shape
    out, train_out = [], []
    for fold in range(N_FOLDS):
        train = rows[(rows["label"] == 0) & (rows["fold"] >= 0) & (rows["fold"] != fold)]
        test = rows[rows["eval_fold"] == fold]
        if train.empty or test.empty:
            continue
        train_feat = features[train.index].float()
        memory = train_feat.permute(0, 2, 3, 1).reshape(-1, c).to(device)
        card_codes = {card: i for i, card in enumerate(sorted(train["card_id"].unique()))}
        owners = [card_codes[card] for card in train["card_id"]]
        owner = torch.tensor(owners, device=device).repeat_interleave(h * w)

        boxes = to_map_boxes(union_layout(train["image_path"]), (1, 1), (h, w))
        fields = list(boxes)
        train_maps = nn_maps(train_feat, memory, owner, owners)
        train_fs = field_scores(train_maps, boxes)
        mu, sd = train_fs.mean(axis=0), train_fs.std(axis=0) + 1e-8
        train_scores = ((train_fs - mu) / sd).max(axis=1)
        threshold = threshold_for_bpcer(train_scores, bpcer=0.05)
        train_part = train[["image_path", "card_id", "template", "device", "fold"]].copy()
        train_part["model_fold"], train_part["score"] = fold, train_scores
        train_part["plain_score"] = train_maps.amax(dim=(1, 2)).numpy()
        train_out.append(train_part)

        test_maps = nn_maps(features[test.index].float(), memory)
        z = (field_scores(test_maps, boxes) - mu) / sd
        part = test[["image_path", "card_id", "template", "attack", "device", "label", "fold", "eval_fold"]].copy()
        part["score"] = z.max(axis=1)
        part["threshold"] = threshold
        # ablation: plain PatchCore on the same memory bank (largest patch distance in the whole image)
        part["plain_score"] = test_maps.amax(dim=(1, 2)).numpy()
        part["plain_threshold"] = threshold_for_bpcer(train_part["plain_score"], bpcer=0.05)
        part["top_field"] = [fields[k] for k in z.argmax(axis=1)]
        part["altered_fields"] = [";".join(sorted(read_regions(p)[1])) for p in test["image_path"]]
        out.append(part)
        del memory, owner
    return pd.concat(out, ignore_index=True), pd.concat(train_out, ignore_index=True)


def summarize(scores: pd.DataFrame) -> dict:
    results = {}
    for attack, group in ATTACK_GROUPS.items():
        forged = scores[scores["attack"] == attack]
        if forged.empty:
            continue
        genuine = scores[(scores["label"] == 0) & scores["template"].isin(forged["template"].unique())]
        subset = pd.concat([genuine, forged])
        hits = [top in alt.split(";") for top, alt in zip(forged["top_field"], forged["altered_fields"])]
        rejected = subset["score"] >= subset["threshold"]
        results[attack] = {
            "category": group,
            "auroc": auroc(subset["label"], subset["score"]),
            "auroc_per_fold": [auroc(g["label"], g["score"]) for _, g in subset.groupby("eval_fold")
                               if g["label"].nunique() == 2],
            "apcer": float((~rejected[subset["label"] == 1]).mean()),
            "bpcer": float(rejected[subset["label"] == 0].mean()),
            "field_hit_rate": float(np.mean(hits)),
            "n_genuine": int(len(genuine)), "n_forged": int(len(forged)),
            "templates": sorted(forged["template"].unique()),
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--templates", nargs="+", default=None, help="default: all templates")
    parser.add_argument("--jpeg", choices=["equal", "raw"], default="equal")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--name", default=None, help="results subfolder (default: the jpeg setting)")
    parser.add_argument("--size", type=int, nargs=2, default=list(DEFAULT_SIZE), metavar=("H", "W"),
                        help="input height and width (default: the frozen 256 384)")
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    index = fantasyid_eval_index()
    templates = args.templates or sorted(index["template"].unique())
    out_dir = ROOT / "results" / "fantasyid" / "field_patchcore" / (args.name or args.jpeg)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = PatchFeatures().to(device).eval()

    parts = []
    for template in templates:
        part_path = out_dir / "per_template" / f"{template}.csv"
        train_path = out_dir / "per_template" / f"{template}_train.csv"
        if part_path.exists() and train_path.exists():
            part = pd.read_csv(part_path, keep_default_na=False)
        else:
            part, train_part = run_template(model, index[index["template"] == template],
                                            FANTASY_JPEG_DIRS[args.jpeg], device, args)
            part_path.parent.mkdir(exist_ok=True)
            part.to_csv(part_path, index=False)
            train_part.to_csv(train_path, index=False)
        print(f"{template}: {len(part)} test images, AUROC (all attacks) {auroc(part['label'], part['score']):.3f}")
        parts.append(part)

    scores = pd.concat(parts, ignore_index=True)
    scores.to_csv(out_dir / "test_scores.csv", index=False)
    results = {"jpeg": args.jpeg, "templates": templates, "attacks": summarize(scores)}
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
