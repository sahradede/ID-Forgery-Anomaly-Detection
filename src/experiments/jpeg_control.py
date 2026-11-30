"""Control experiment: is there a residual JPEG shortcut after re-encoding?

In `data/sidtd_q75` genuine images have been JPEG-compressed at quality 75 once
(original quality 92 -> 75), while forged images have been compressed at quality 75 twice
(they were saved at 75 when forged and re-encoded at 75 again). If a classifier could tell
single from double compression, it could still separate genuine from forged documents
without looking at the forgery.

This script trains the supervised baseline (same model, input size, augmentation and
epochs) on a task whose ONLY difference between the classes is that history:
  class 0 = genuine document as stored in data/sidtd_q75 (compressed once at 75),
  class 1 = the same genuine document re-encoded once more at quality 75.
Both classes contain exactly the same documents, so content cannot help. Test AUROC near
0.5 means the double compression is not a usable shortcut for this pipeline.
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

from src.data.datasets import SIDTD_Q75_DIR, default_transform, sidtd_rows
from src.evaluation.metrics import auroc
from src.inference.predictor import jpeg_q75
from src.models.baseline import build_model, predict, train_transform

ROOT = Path(__file__).resolve().parents[2]


class RecompressionDataset(Dataset):
    """Every genuine document twice: as stored (label 0) and re-encoded at quality 75 (label 1)."""

    def __init__(self, split: str, transform, doc_types=None):
        rows = sidtd_rows(split, doc_types=doc_types, genuine_only=True)[["image_path", "group"]]
        self.rows = pd.concat([rows.assign(label=0), rows.assign(label=1)], ignore_index=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        row = self.rows.iloc[i]
        image = Image.open(SIDTD_Q75_DIR / row["image_path"]).convert("RGB")
        if row["label"] == 1:
            image = jpeg_q75(image)
        return {"image": self.transform(image), "label": int(row["label"]), "path": row["image_path"]}


def group_bootstrap_auroc(labels, scores, groups, n_boot: int = 2000, seed: int = 0) -> list[float]:
    """95% interval for AUROC, resampling documents (each holds both of its versions)."""
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    members = {g: np.where(groups == g)[0] for g in unique}
    values = []
    while len(values) < n_boot:
        idx = np.concatenate([members[g] for g in rng.choice(unique, len(unique))])
        if len(np.unique(labels[idx])) < 2:  # a replicate without one class has no AUROC
            continue
        values.append(auroc(labels[idx], scores[idx]))
    return [round(float(np.percentile(values, 2.5)), 3), round(float(np.percentile(values, 97.5)), 3)]


def mean_abs_difference(rows: pd.DataFrame, n: int = 20) -> float:
    """Average absolute pixel difference (0-255) between single and double compression."""
    diffs = []
    for path in rows["image_path"].head(n):
        once = np.asarray(Image.open(SIDTD_Q75_DIR / path).convert("RGB"), dtype=np.float32)
        twice = np.asarray(jpeg_q75(Image.open(SIDTD_Q75_DIR / path)), dtype=np.float32)
        diffs.append(np.abs(once - twice).mean())
    return float(np.mean(diffs))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--doc-types", nargs="+", default=None, help="default: all document types")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    train_ds = RecompressionDataset("train", train_transform(), args.doc_types)
    val_ds = RecompressionDataset("val", default_transform(), args.doc_types)
    test_ds = RecompressionDataset("test", default_transform(), args.doc_types)
    loader_args = {"batch_size": args.batch_size, "num_workers": args.workers}
    train_loader = DataLoader(train_ds, shuffle=True, **loader_args)
    val_loader, test_loader = DataLoader(val_ds, **loader_args), DataLoader(test_ds, **loader_args)
    print(f"device {device} | train {len(train_ds)} | val {len(val_ds)} | test {len(test_ds)}")
    print(f"mean absolute pixel difference, single vs double: {mean_abs_difference(test_ds.rows):.3f} (0-255 scale)")

    model = build_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    out_dir = ROOT / "results" / "jpeg_control"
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
        print(f"epoch {epoch}/{args.epochs} | train loss {total / len(train_ds):.4f} | val AUROC {val_auroc:.4f}")
        if val_auroc > best_val:
            best_val = val_auroc
            torch.save(model.state_dict(), out_dir / "best.pt")

    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device))
    y, s = predict(model, test_loader, device)
    groups = test_ds.rows["group"].to_numpy()
    results = {
        "epochs": args.epochs, "seed": args.seed, "best_val_auroc": best_val,
        "test_auroc": auroc(y, s), "test_auroc_ci_group": group_bootstrap_auroc(y, s, groups),
        "n_documents": int(len(test_ds) // 2),
    }
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
