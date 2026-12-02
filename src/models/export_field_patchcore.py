"""Fit field-aware PatchCore for the product and save one artifact per document type.

An artifact holds everything needed at inference time: the genuine memory bank (float16),
the field boxes on the feature map, per-field statistics and a per-type threshold set on
the validation genuine documents (BPCER 5%).

--reference templates: fitted on the genuine training templates (the SIDTD reference results).
--reference phone (default for the product): fitted exactly as evaluated in E4c, on genuine
smartphone frames of the training documents (statistics leave-one-video-out) with the threshold on
frames of the validation documents. E4 showed that a template-fitted model rejects every genuine
phone capture; the phone-fitted one rejected 4.8% of them (docs/results.md).
Images given to the artifact must be the document cropped and rectified to the template geometry.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image

from src.data.datasets import DEFAULT_SIZE, SIDTD_EQ_DIR, sidtd_dataset
from src.evaluation.metrics import threshold_for_bpcer
from src.models.field_patchcore import field_layout, field_scores, nn_maps, to_map_boxes
from src.models.patchcore import PatchFeatures, extract

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIRS = {"templates": ROOT / "results" / "artifacts" / "field_patchcore",
                 "phone": ROOT / "results" / "artifacts" / "field_patchcore_phone"}


def fit(model: torch.nn.Module, doc_type: str, device: torch.device,
        batch_size: int = 8, workers: int = 4) -> dict:
    train_ds = sidtd_dataset("train", doc_types=[doc_type], genuine_only=True)
    val_ds = sidtd_dataset("val", doc_types=[doc_type], genuine_only=True)

    train_feat = extract(model, train_ds, device, batch_size, workers)
    n, c, h, w = train_feat.shape
    memory = train_feat.permute(0, 2, 3, 1).reshape(-1, c).to(device)
    owner = torch.arange(n, device=device).repeat_interleave(h * w)

    layout = field_layout(doc_type, train_ds.rows["source"])
    source_size = Image.open(SIDTD_EQ_DIR / train_ds.rows["image_path"].iloc[0]).size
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


def fit_phone(model: torch.nn.Module, doc_type: str, device: torch.device,
              batch_size: int = 8, workers: int = 4) -> dict:
    import pandas as pd
    from src.experiments.sidtd_clips_e4 import FrameDataset

    reference = pd.read_csv(ROOT / "splits" / "sidtd_clips_reference.csv")
    train = reference[(reference["doc_type"] == doc_type) & (reference["split"] == "train")].reset_index(drop=True)
    val = reference[(reference["doc_type"] == doc_type) & (reference["split"] == "val")]
    train_feat = extract(model, FrameDataset(train), device, batch_size, workers)
    n, c, h, w = train_feat.shape
    memory = train_feat.permute(0, 2, 3, 1).reshape(-1, c).to(device)
    video_ids = pd.factorize(train["video"])[0]
    owner = torch.as_tensor(video_ids, device=device).repeat_interleave(h * w)
    layout = field_layout(doc_type, train["source"].unique())
    source_size = Image.open(SIDTD_EQ_DIR / train["template_path"].iloc[0]).size
    boxes = to_map_boxes(layout, source_size, (h, w))
    train_fs = field_scores(nn_maps(train_feat, memory, owner, list(video_ids)), boxes)
    mu, sd = train_fs.mean(axis=0), train_fs.std(axis=0) + 1e-8
    val_fs = field_scores(nn_maps(extract(model, FrameDataset(val), device, batch_size, workers), memory), boxes)
    threshold = threshold_for_bpcer(((val_fs - mu) / sd).max(axis=1), bpcer=0.05)
    return {"doc_type": doc_type, "reference": "phone", "memory": memory.half().cpu(), "boxes": boxes,
            "field_mean": torch.tensor(mu), "field_std": torch.tensor(sd), "threshold": float(threshold),
            "input_size": DEFAULT_SIZE, "map_size": (h, w), "source_size": source_size}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--doc-types", nargs="+", default=["esp_id"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--reference", choices=["phone", "templates"], default="phone")
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = PatchFeatures().to(device).eval()
    out_dir = ARTIFACT_DIRS[args.reference]
    out_dir.mkdir(parents=True, exist_ok=True)
    fitter = fit_phone if args.reference == "phone" else fit
    for doc_type in args.doc_types:
        artifact = fitter(model, doc_type, device, workers=args.workers)
        path = out_dir / f"{doc_type}.pt"
        torch.save(artifact, path)
        print(f"{doc_type}: {len(artifact['boxes'])} fields, threshold {artifact['threshold']:.3f}, "
              f"{path.stat().st_size / 1e6:.0f} MB -> {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
