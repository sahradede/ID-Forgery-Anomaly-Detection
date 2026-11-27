"""Fit field-aware PatchCore for the product and save one artifact per document type.

An artifact holds everything needed at inference time: the genuine memory bank (float16),
the field boxes on the feature map, per-field statistics and a per-type threshold set on
the validation genuine documents (BPCER 5%).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image

from src.data.datasets import DEFAULT_SIZE, SIDTD_Q75_DIR, sidtd_dataset
from src.evaluation.metrics import threshold_for_bpcer
from src.models.field_patchcore import field_layout, field_scores, nn_maps, to_map_boxes
from src.models.patchcore import PatchFeatures, extract

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = ROOT / "results" / "artifacts" / "field_patchcore"


def fit(model: torch.nn.Module, doc_type: str, device: torch.device,
        batch_size: int = 8, workers: int = 4) -> dict:
    train_ds = sidtd_dataset("train", doc_types=[doc_type], genuine_only=True)
    val_ds = sidtd_dataset("val", doc_types=[doc_type], genuine_only=True)

    train_feat = extract(model, train_ds, device, batch_size, workers)
    n, c, h, w = train_feat.shape
    memory = train_feat.permute(0, 2, 3, 1).reshape(-1, c).to(device)
    owner = torch.arange(n, device=device).repeat_interleave(h * w)

    layout = field_layout(doc_type, train_ds.rows["source"])
    source_size = Image.open(SIDTD_Q75_DIR / train_ds.rows["image_path"].iloc[0]).size
    boxes = to_map_boxes(layout, source_size, (h, w))

    train_fs = field_scores(nn_maps(train_feat, memory, owner, list(range(n))), boxes)
    mu, sd = train_fs.mean(axis=0), train_fs.std(axis=0) + 1e-8
    val_fs = field_scores(nn_maps(extract(model, val_ds, device, batch_size, workers), memory), boxes)
    threshold = threshold_for_bpcer(((val_fs - mu) / sd).max(axis=1), bpcer=0.05)

    return {
        "doc_type": doc_type,
        "memory": memory.half().cpu(),
        "boxes": boxes,
        "field_mean": torch.tensor(mu),
        "field_std": torch.tensor(sd),
        "threshold": float(threshold),
        "input_size": DEFAULT_SIZE,
        "map_size": (h, w),
        "source_size": source_size,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--doc-types", nargs="+", default=["esp_id"])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = PatchFeatures().to(device).eval()
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    for doc_type in args.doc_types:
        artifact = fit(model, doc_type, device, workers=args.workers)
        path = ARTIFACT_DIR / f"{doc_type}.pt"
        torch.save(artifact, path)
        print(f"{doc_type}: {len(artifact['boxes'])} fields, threshold {artifact['threshold']:.3f}, "
              f"{path.stat().st_size / 1e6:.0f} MB -> {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
