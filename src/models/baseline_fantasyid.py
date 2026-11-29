"""Supervised baseline on FantasyID: EfficientNet-B0, same settings as the SIDTD baseline.

Card-grouped cross-validation over the 5 evaluation folds. For test fold k the validation fold is
(k + 1) % 5 and the other three folds are for training. The model is trained on genuine captures
and on the attacks FantasyID provides for training (digital_1, digital_2); validation uses the same
classes, so no unseen attack is used for model selection. Every test image is scored once, by the
model of its fold. Test attacks: digital_1/2 (seen), digital_3, facedancer, textdiffuser.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data.datasets import FANTASY_JPEG_DIRS, IDDocumentDataset, default_transform
from src.data.fantasyid_protocol import N_FOLDS, SEEN_BY_SUPERVISED, fantasyid_eval_index
from src.evaluation.metrics import auroc
from src.models.baseline import build_model, predict, train_transform

ROOT = Path(__file__).resolve().parents[2]


def trainable(rows: pd.DataFrame, folds: list[int]) -> pd.DataFrame:
    """Genuine captures and seen attacks of cards in the given folds."""
    keep = rows["fold"].isin(folds) & ((rows["label"] == 0) | rows["attack"].isin(SEEN_BY_SUPERVISED))
    return rows[keep]


def run_fold(fold: int, index: pd.DataFrame, root: Path, device, args, out_dir: Path) -> pd.DataFrame:
    fold_dir = out_dir / f"fold{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    val_fold = (fold + 1) % N_FOLDS
    train_rows = trainable(index, [f for f in range(N_FOLDS) if f not in (fold, val_fold)])
    val_rows = trainable(index, [val_fold])
    test_rows = index[index["eval_fold"] == fold]

    loader_args = {"batch_size": args.batch_size, "num_workers": args.workers}
    train_loader = DataLoader(IDDocumentDataset(train_rows, root, train_transform()), shuffle=True, **loader_args)
    val_loader = DataLoader(IDDocumentDataset(val_rows, root, default_transform()), **loader_args)
    print(f"fold {fold} | train {len(train_rows)} | val {len(val_rows)} | test {len(test_rows)}")

    torch.manual_seed(args.seed + fold)
    model = build_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    best_val, start_epoch = -1.0, 1
    last_path = fold_dir / "last.pt"
    if last_path.exists():
        checkpoint = torch.load(last_path, map_location=device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        best_val, start_epoch = checkpoint["best_val"], checkpoint["epoch"] + 1
        print(f"Resumed after epoch {checkpoint['epoch']} (best val AUROC {best_val:.4f})")

    for epoch in range(start_epoch, args.epochs + 1):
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
        print(f"fold {fold} epoch {epoch}/{args.epochs} | train loss {total / len(train_rows):.4f} "
              f"| val AUROC {val_auroc:.4f}")
        if val_auroc > best_val:
            best_val = val_auroc
            torch.save(model.state_dict(), fold_dir / "best.pt")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "epoch": epoch, "best_val": best_val}, last_path)

    model.load_state_dict(torch.load(fold_dir / "best.pt", map_location=device))
    _, scores = predict(model, DataLoader(IDDocumentDataset(test_rows, root, default_transform()), **loader_args),
                        device)
    part = test_rows[["image_path", "card_id", "template", "attack", "device", "label", "fold", "eval_fold"]].copy()
    part["score"] = scores
    part.to_csv(fold_dir / "test_scores.csv", index=False)
    (fold_dir / "metrics.json").write_text(json.dumps({"fold": fold, "val_fold": val_fold,
                                                        "best_val_auroc": best_val}, indent=2))
    return part


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folds", type=int, nargs="+", default=list(range(N_FOLDS)))
    parser.add_argument("--jpeg", choices=["equal", "raw"], default="equal")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--templates", nargs="+", default=None, help="default: all templates (smoke tests only)")
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    index = fantasyid_eval_index()
    if args.templates:
        index = index[index["template"].isin(args.templates)]
    out_dir = ROOT / "results" / "fantasyid" / "baseline" / f"{args.jpeg}_s{args.seed}"
    for fold in args.folds:
        if (out_dir / f"fold{fold}" / "test_scores.csv").exists():
            print(f"fold {fold}: done, skipped")
            continue
        run_fold(fold, index, FANTASY_JPEG_DIRS[args.jpeg], device, args, out_dir)

    parts = [pd.read_csv(p) for p in sorted(out_dir.glob("fold*/test_scores.csv"))]
    if len(parts) == N_FOLDS:
        pd.concat(parts, ignore_index=True).to_csv(out_dir / "test_scores.csv", index=False)
        print(f"All folds done: {out_dir.relative_to(ROOT) / 'test_scores.csv'}")


if __name__ == "__main__":
    main()
