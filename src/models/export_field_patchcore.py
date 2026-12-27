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

--fantasyid TEMPLATE: the fold-0 model of the FantasyID protocol for one card template at 384x576
(genuine captures of folds 1-4, statistics leave-one-card-out), saved as fantasyid_<template>.pt next to
the phone artifacts. Its threshold is set on the genuine captures of fold 0, which the model never saw
(docs/decisions.md, 2026-12-16), so fold-0 genuine images in the demo are calibration images; fold-0
attacks are unseen by both the model and the threshold.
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
FANTASYID_TOP_M = 9  # selected on the seen attacks (docs/decisions.md, 2026-12-26)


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


def fit_fantasyid(model: torch.nn.Module, template: str, device: torch.device,
                  batch_size: int = 4, workers: int = 4, size: tuple[int, int] = (384, 576)) -> dict:
    """Fold-0 model of one FantasyID template at the selected resolution (docs/decisions.md, 2026-12-16).

    Memory bank and per-field statistics as in the evaluation (genuine captures of folds 1-4, statistics
    leave-one-card-out). The threshold is set at BPCER 5% on the genuine captures of fold 0, which the
    model never saw (the calibration rule of 2026-12-16), not on its own training scores.
    """
    from src.data.datasets import FANTASY_JPEG_DIRS
    from src.data.fantasyid_protocol import fantasyid_eval_index, union_layout
    from src.models.field_patchcore_fantasyid import extract_half

    index = fantasyid_eval_index()
    rows = index[index["template"] == template]
    train = rows[(rows["label"] == 0) & (rows["fold"] >= 1)].reset_index(drop=True)
    held_out = rows[(rows["label"] == 0) & (rows["eval_fold"] == 0)].reset_index(drop=True)
    root = FANTASY_JPEG_DIRS["equal"]
    features = extract_half(model, train, root, device, batch_size, workers, size).float()
    n, c, h, w = features.shape
    memory = features.permute(0, 2, 3, 1).reshape(-1, c).to(device)
    codes = {card: i for i, card in enumerate(sorted(train["card_id"].unique()))}
    owners = [codes[card] for card in train["card_id"]]
    owner = torch.tensor(owners, device=device).repeat_interleave(h * w)
    boxes = to_map_boxes(union_layout(train["image_path"]), (1, 1), (h, w))
    train_fs = field_scores(nn_maps(features, memory, owner, owners), boxes, FANTASYID_TOP_M)
    mu, sd = train_fs.mean(axis=0), train_fs.std(axis=0) + 1e-8
    held_fs = field_scores(nn_maps(extract_half(model, held_out, root, device, batch_size, workers, size).float(),
                                   memory), boxes, FANTASYID_TOP_M)
    threshold = threshold_for_bpcer(((held_fs - mu) / sd).max(axis=1), bpcer=0.05)
    return {"doc_type": f"fantasyid_{template}", "reference": "fantasyid folds 1-4",
            "threshold_rule": f"BPCER 5% on {len(held_out)} unseen genuine captures (fold 0)",
            "memory": memory.half().cpu(), "boxes": boxes, "field_mean": torch.tensor(mu),
            "field_std": torch.tensor(sd), "threshold": float(threshold), "top_m": FANTASYID_TOP_M,
            "input_size": tuple(size),
            "map_size": (h, w), "source_size": (1, 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--doc-types", nargs="+", default=["esp_id"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--reference", choices=["phone", "templates"], default="phone")
    parser.add_argument("--fantasyid", nargs="+", default=None, metavar="TEMPLATE",
                        help="export FantasyID fold-0 models for these templates instead")
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = PatchFeatures().to(device).eval()
    out_dir = ARTIFACT_DIRS["phone" if args.fantasyid else args.reference]
    out_dir.mkdir(parents=True, exist_ok=True)
    fitter = fit_fantasyid if args.fantasyid else (fit_phone if args.reference == "phone" else fit)
    for doc_type in args.fantasyid or args.doc_types:
        artifact = fitter(model, doc_type, device, workers=args.workers)
        path = out_dir / f"{artifact['doc_type']}.pt"
        torch.save(artifact, path)
        print(f"{doc_type}: {len(artifact['boxes'])} fields, threshold {artifact['threshold']:.3f}, "
              f"{path.stat().st_size / 1e6:.0f} MB -> {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
