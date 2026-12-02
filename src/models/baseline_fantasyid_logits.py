"""Logits of the trained FantasyID supervised baselines, for the hybrid model.

For every seed and fold the best checkpoint (best.pt, chosen on its validation fold) scores
- the genuine captures of its validation fold, (k + 1) % 5, used to normalize and threshold it,
- the images of its test fold.
Logits are saved instead of probabilities: probabilities of confident predictions round to 0 or 1
in float32 and tie. Nothing is trained; the test logits must rank like the saved test probabilities.
Writes results/fantasyid/baseline/equal_transplanted_s<seed>/fold<k>/{val_genuine_logits.csv, test_logits.csv}.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.datasets import FANTASY_JPEG_DIRS, IDDocumentDataset, default_transform
from src.data.fantasyid_protocol import N_FOLDS, fantasyid_eval_index
from src.models.baseline import build_model

ROOT = Path(__file__).resolve().parents[2]
COLUMNS = ["image_path", "card_id", "template", "attack", "device", "label", "fold", "eval_fold"]


@torch.no_grad()
def logits(model, rows: pd.DataFrame, device, args) -> np.ndarray:
    loader = DataLoader(IDDocumentDataset(rows, FANTASY_JPEG_DIRS["equal"], default_transform()),
                        batch_size=args.batch_size, num_workers=args.workers)
    model.eval()
    return torch.cat([model(b["image"].to(device)).squeeze(1).float().cpu() for b in loader]).numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--templates", nargs="+", default=None, help="default: all (smoke tests only)")
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    index = fantasyid_eval_index()
    if args.templates:
        index = index[index["template"].isin(args.templates)]
    for seed in args.seeds:
        for fold in range(N_FOLDS):
            fold_dir = ROOT / "results" / "fantasyid" / "baseline" / f"equal_transplanted_s{seed}" / f"fold{fold}"
            if (fold_dir / "test_logits.csv").exists():
                print(f"seed {seed} fold {fold}: done, skipped")
                continue
            model = build_model().to(device)
            model.load_state_dict(torch.load(fold_dir / "best.pt", map_location=device))
            val_fold = (fold + 1) % N_FOLDS
            val = index[(index["fold"] == val_fold) & (index["label"] == 0)]
            test = index[index["eval_fold"] == fold]
            for rows, name in [(val, "val_genuine_logits.csv"), (test, "test_logits.csv")]:
                part = rows[COLUMNS].copy()
                part["logit"] = logits(model, rows, device, args)
                part["model_fold"] = fold
                part.to_csv(fold_dir / name, index=False)
            saved = pd.read_csv(fold_dir / "test_scores.csv").set_index("image_path")["score"]
            new = pd.read_csv(fold_dir / "test_logits.csv").set_index("image_path")["logit"]
            agree = np.corrcoef(saved.loc[new.index].rank(), new.rank())[0, 1]
            print(f"seed {seed} fold {fold}: {len(val)} validation genuine, {len(test)} test images, "
                  f"rank agreement with saved test scores {agree:.4f}", flush=True)


if __name__ == "__main__":
    main()
