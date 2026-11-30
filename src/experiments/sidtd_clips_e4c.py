"""E4c: field-aware PatchCore fitted on genuine smartphone frames instead of templates (docs/decisions.md).

Per document type, the memory bank and the field statistics come from genuine frames of the training
documents (splits/sidtd_clips_reference.csv: two frames per video), with statistics computed
leave-one-video-out. The threshold is set at BPCER 5% on the frames of the validation documents.
Everything else is the frozen method: WideResNet-50 layer2+layer3, 256x384, full memory bank,
union field boxes of the training documents, document score = largest field z-score. The test
frames, compression handling and metrics are those of E4 (src/experiments/sidtd_clips_e4.py).
Outputs: results/sidtd_clips_e4c/{frame_scores.csv, threshold.json, metrics.json}.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.data.datasets import SIDTD_JPEG_DIRS
from src.evaluation.metrics import threshold_for_bpcer
from src.experiments.sidtd_clips_e4 import FrameDataset, summarize
from src.models.field_patchcore import field_layout, field_scores, nn_maps, to_map_boxes
from src.models.patchcore import PatchFeatures, extract

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "sidtd_clips_e4c"


def score_all(args) -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = PatchFeatures().to(device).eval()
    reference = pd.read_csv(ROOT / "splits" / "sidtd_clips_reference.csv")
    test = pd.read_csv(ROOT / "splits" / "sidtd_clips_test.csv")
    frame_parts, val_parts = [], []
    for doc_type in sorted(reference["doc_type"].unique()):
        train = reference[(reference["doc_type"] == doc_type) & (reference["split"] == "train")].reset_index(drop=True)
        val = reference[(reference["doc_type"] == doc_type) & (reference["split"] == "val")]
        train_feat = extract(model, FrameDataset(train), device, args.batch_size, args.workers)
        n, c, h, w = train_feat.shape
        memory = train_feat.permute(0, 2, 3, 1).reshape(-1, c).to(device)
        video_ids = pd.factorize(train["video"])[0]
        owner = torch.as_tensor(video_ids, device=device).repeat_interleave(h * w)
        layout = field_layout(doc_type, train["source"].unique())
        image_size = Image.open(SIDTD_JPEG_DIRS["equal"] / train["template_path"].iloc[0]).size
        boxes = to_map_boxes(layout, image_size, (h, w))
        fields = list(boxes)
        train_fs = field_scores(nn_maps(train_feat, memory, owner, list(video_ids)), boxes)
        mu, sd = train_fs.mean(axis=0), train_fs.std(axis=0) + 1e-8

        def z_scores(rows: pd.DataFrame) -> np.ndarray:
            feats = extract(model, FrameDataset(rows), device, args.batch_size, args.workers)
            return (field_scores(nn_maps(feats, memory), boxes) - mu) / sd

        val_parts.append(z_scores(val).max(axis=1))
        rows = test[test["doc_type"] == doc_type].reset_index(drop=True).copy()
        z = z_scores(rows)
        rows["score"], rows["top_field"] = z.max(axis=1), [fields[k] for k in z.argmax(axis=1)]
        rows["z"] = [json.dumps(dict(zip(fields, map(float, r)))) for r in z]
        frame_parts.append(rows)
        print(f"{doc_type}: memory from {n} frames of {len(set(video_ids))} videos, {len(rows)} test frames scored",
              flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat(frame_parts).to_csv(OUT / "frame_scores.csv", index=False)
    (OUT / "threshold.json").write_text(json.dumps(
        {"threshold": threshold_for_bpcer(np.concatenate(val_parts), bpcer=0.05)}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    if not args.summary_only:
        score_all(args)
    print(json.dumps(summarize(OUT), indent=2))


if __name__ == "__main__":
    main()
