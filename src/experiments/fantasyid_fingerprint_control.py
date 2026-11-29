"""Control experiment: do digital_1 / digital_2 attacks carry a global processing fingerprint?

Outside the altered fields, digital_1 and digital_2 images still differ from their genuine capture
by about 0.6 grey levels on average after JPEG equalization, spread over the whole image
(facedancer and textdiffuser: about 0; digital_3: about 0.1). A supervised model trained on
digital_1/2 could learn this fingerprint instead of the forgery, which would inflate its results
on seen attacks and hurt it on unseen ones for a reason that has nothing to do with forgery.

Here every digital_1/2 image gets the pixels of its own genuine capture back inside the altered
fields (with a margin), so the forgery is gone and only the fingerprint remains. The supervised
baseline (same model, input size, augmentation, epochs) is trained to separate these images from
genuine captures, on one fold of the FantasyID protocol (test fold 0, validation fold 1).
Test AUROC near 0.5: the fingerprint is not usable at 256x384 and the protocol stands.
Clearly above 0.5: the supervised comparison on FantasyID needs a fix before it is run.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.data.datasets import FANTASY_JPEG_DIRS, default_transform
from src.data.fantasyid_protocol import N_FOLDS, SEEN_BY_SUPERVISED, fantasyid_eval_index, read_regions
from src.evaluation.metrics import auroc
from src.experiments.jpeg_control import group_bootstrap_auroc
from src.models.baseline import build_model, predict, train_transform

ROOT = Path(__file__).resolve().parents[2]
MARGIN = 0.03  # fraction of the image width/height added around each altered field


def fingerprint_rows(index: pd.DataFrame, folds: list[int]) -> pd.DataFrame:
    """Genuine captures (label 0) and digital_1/2 attacks with their genuine path (label 1)."""
    rows = index[index["fold"].isin(folds)]
    genuine = rows[rows["label"] == 0]
    attacks = rows[rows["attack"].isin(SEEN_BY_SUPERVISED)]
    pair = genuine.set_index(["card_id", "device"])["image_path"]
    attacks = attacks.assign(genuine_path=[pair.get((c, d)) for c, d in zip(attacks["card_id"], attacks["device"])])
    attacks = attacks[attacks["genuine_path"].notna()]
    keep = genuine[genuine["card_id"].isin(attacks["card_id"])]
    return pd.concat([keep.assign(genuine_path=None), attacks], ignore_index=True)


class FingerprintDataset(Dataset):
    def __init__(self, rows: pd.DataFrame, root: Path, transform):
        self.rows, self.root, self.transform = rows.reset_index(drop=True), root, transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        row = self.rows.iloc[i]
        image = np.asarray(Image.open(self.root / row["image_path"]).convert("RGB")).copy()
        if row["label"] == 1:
            genuine = np.asarray(Image.open(self.root / row["genuine_path"]).convert("RGB"))
            h, w = image.shape[:2]
            boxes, altered = read_regions(row["image_path"])
            for key in altered:
                if key not in boxes:
                    continue
                x0, y0, x1, y1 = boxes[key]
                ys = slice(max(0, int((y0 - MARGIN) * h)), min(h, int(np.ceil((y1 + MARGIN) * h))))
                xs = slice(max(0, int((x0 - MARGIN) * w)), min(w, int(np.ceil((x1 + MARGIN) * w))))
                image[ys, xs] = genuine[ys, xs]
        return {"image": self.transform(Image.fromarray(image)), "label": int(row["label"]), "path": row["image_path"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--templates", nargs="+", default=None, help="default: all (smoke tests only)")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    index = fantasyid_eval_index()
    if args.templates:
        index = index[index["template"].isin(args.templates)]
    root = FANTASY_JPEG_DIRS["equal"]
    test_fold, val_fold = 0, 1
    train_rows = fingerprint_rows(index, [f for f in range(N_FOLDS) if f not in (test_fold, val_fold)])
    val_rows, test_rows = fingerprint_rows(index, [val_fold]), fingerprint_rows(index, [test_fold])

    loader_args = {"batch_size": args.batch_size, "num_workers": args.workers}
    train_loader = DataLoader(FingerprintDataset(train_rows, root, train_transform()), shuffle=True, **loader_args)
    val_loader = DataLoader(FingerprintDataset(val_rows, root, default_transform()), **loader_args)
    test_loader = DataLoader(FingerprintDataset(test_rows, root, default_transform()), **loader_args)
    print(f"device {device} | train {len(train_rows)} | val {len(val_rows)} | test {len(test_rows)}")

    model = build_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    out_dir = ROOT / "results" / "fantasyid" / "fingerprint_control"
    out_dir.mkdir(parents=True, exist_ok=True)
    best_val = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for batch in train_loader:
            y = batch["label"].float().to(device)
            loss = criterion(model(batch["image"].to(device)).squeeze(1), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
        y_val, s_val = predict(model, val_loader, device)
        val_auroc = auroc(y_val, s_val)
        print(f"epoch {epoch}/{args.epochs} | train loss {total / len(train_rows):.4f} | val AUROC {val_auroc:.4f}")
        if val_auroc > best_val:
            best_val = val_auroc
            torch.save(model.state_dict(), out_dir / "best.pt")

    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device))
    y, s = predict(model, test_loader, device)
    results = {"epochs": args.epochs, "seed": args.seed, "margin": MARGIN, "best_val_auroc": best_val,
               "test_auroc": auroc(y, s),
               "test_auroc_ci_group": group_bootstrap_auroc(y, s, test_rows["card_id"].to_numpy()),
               "n_genuine": int((y == 0).sum()), "n_attacks": int((y == 1).sum())}
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
