"""E4: the frozen field-aware PatchCore on SIDTD smartphone frames (design in docs/decisions.md, 2026-11-30).

Per document type the model is fitted exactly as in src/models/field_patchcore.py (genuine training
templates of data/sidtd_q75x2, leave-one-document-out field statistics) and the threshold is set at
BPCER 5% on the validation genuine templates. It then scores the test templates (reference) and the
frames listed in splits/sidtd_clips_test.csv.

Compression: genuine frames are JPEG quality 95 (4:2:0), forged frames are PNG. Forged frames are
first encoded once at quality 95, 4:2:0, so that both classes then share the same history; every
frame is then compressed twice at quality 75 like the training templates.

E4a: BPCER of genuine frames (per frame, per video by median score), bootstrap over videos.
E4b: AUROC forged against genuine frames, field hit rate, and the control on unaltered fields,
bootstrap over source groups.
Outputs: results/sidtd_clips/{frame_scores.csv, template_scores.csv, metrics.json}.
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.data.datasets import SIDTD_JPEG_DIRS, default_transform, sidtd_dataset, sidtd_rows
from src.evaluation.metrics import auroc, pad_metrics, threshold_for_bpcer
from src.experiments.jpeg_control import group_bootstrap_auroc
from src.inference.predictor import match_training_compression
from src.models.field_patchcore import field_layout, field_scores, nn_maps, to_map_boxes
from src.models.patchcore import PatchFeatures, extract

ROOT = Path(__file__).resolve().parents[2]
FRAMES_DIR = ROOT / "data" / "sidtd_clips" / "files"
OUT = ROOT / "results" / "sidtd_clips"
CONTROL_RULE = {"min_auroc": 0.60}


def jpeg(image: Image.Image, quality: int) -> Image.Image:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, "JPEG", quality=quality, subsampling=2)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


class FrameDataset(Dataset):
    def __init__(self, rows: pd.DataFrame):
        self.rows, self.transform = rows.reset_index(drop=True), default_transform()

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        row = self.rows.iloc[i]
        image = Image.open(FRAMES_DIR / row["name"])
        if image.format != "JPEG":  # forged frames: PNG -> the genuine frames' JPEG quality 95 first
            image = jpeg(image, 95)
        image = match_training_compression(image.convert("RGB"))
        return {"image": self.transform(image), "label": int(row["label"]), "path": row["name"]}


def boot_ci(values_by_group: dict, stat, n_boot: int = 2000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    keys = list(values_by_group)
    reps = [stat(np.concatenate([values_by_group[k] for k in rng.choice(keys, len(keys))])) for _ in range(n_boot)]
    return [round(float(np.percentile(reps, 2.5)), 3), round(float(np.percentile(reps, 97.5)), 3)]


def score_all(args) -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = PatchFeatures().to(device).eval()
    frames = pd.read_csv(ROOT / "splits" / "sidtd_clips_test.csv")
    frame_parts, template_parts, val_parts = [], [], []
    for doc_type in sorted(sidtd_rows("train")["doc_type"].unique()):
        train_ds = sidtd_dataset("train", doc_types=[doc_type], genuine_only=True, jpeg="equal")
        val_ds = sidtd_dataset("val", doc_types=[doc_type], genuine_only=True, jpeg="equal")
        test_ds = sidtd_dataset("test", doc_types=[doc_type], jpeg="equal")
        train_feat = extract(model, train_ds, device, args.batch_size, args.workers)
        n, c, h, w = train_feat.shape
        memory = train_feat.permute(0, 2, 3, 1).reshape(-1, c).to(device)
        owner = torch.arange(n, device=device).repeat_interleave(h * w)
        layout = field_layout(doc_type, train_ds.rows["source"])
        image_size = Image.open(SIDTD_JPEG_DIRS["equal"] / train_ds.rows["image_path"].iloc[0]).size
        boxes = to_map_boxes(layout, image_size, (h, w))
        fields = list(boxes)
        train_fs = field_scores(nn_maps(train_feat, memory, owner, list(range(n))), boxes)
        mu, sd = train_fs.mean(axis=0), train_fs.std(axis=0) + 1e-8

        def z_scores(ds) -> np.ndarray:
            return (field_scores(nn_maps(extract(model, ds, device, args.batch_size, args.workers), memory), boxes)
                    - mu) / sd

        def table(rows: pd.DataFrame, z: np.ndarray) -> pd.DataFrame:
            rows = rows.reset_index(drop=True).copy()
            rows["score"], rows["top_field"] = z.max(axis=1), [fields[k] for k in z.argmax(axis=1)]
            rows["z"] = [json.dumps(dict(zip(fields, map(float, row)))) for row in z]
            return rows

        val_parts.append(pd.DataFrame({"doc_type": doc_type, "score": z_scores(val_ds).max(axis=1)}))
        template_parts.append(table(test_ds.rows, z_scores(test_ds)))
        doc_frames = frames[frames["doc_type"] == doc_type]
        frame_parts.append(table(doc_frames, z_scores(FrameDataset(doc_frames))))
        print(f"{doc_type}: {len(doc_frames)} frames scored", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat(frame_parts).to_csv(OUT / "frame_scores.csv", index=False)
    pd.concat(template_parts).to_csv(OUT / "template_scores.csv", index=False)
    (OUT / "threshold.json").write_text(json.dumps(
        {"threshold": threshold_for_bpcer(pd.concat(val_parts)["score"], bpcer=0.05)}))


def summarize(out: Path = OUT) -> dict:
    """Metrics from out/frame_scores.csv; template rows from out/template_scores.csv when present."""
    frames = pd.read_csv(out / "frame_scores.csv", keep_default_na=False)
    has_templates = (out / "template_scores.csv").exists()
    templates = pd.read_csv(out / "template_scores.csv", keep_default_na=False) if has_templates else frames.iloc[:0]
    split = pd.read_csv(ROOT / "splits" / "sidtd_grouped.csv").set_index("image_path")
    if has_templates:
        templates["group"] = split.loc[templates["image_path"], "group"].to_numpy()
    threshold = json.loads((out / "threshold.json").read_text())["threshold"]
    genuine = frames[frames["label"] == 0]

    def rejected(s):
        return float((np.asarray(s) >= threshold).mean())

    per_video = genuine.groupby("video")["score"].median()
    genuine_templates = templates[templates["label"] == 0]
    e4a = {
        "threshold": threshold,
        "bpcer_frames": rejected(genuine["score"]),
        "bpcer_frames_ci": boot_ci({v: g["score"].to_numpy() for v, g in genuine.groupby("video")}, rejected),
        "bpcer_videos_median": rejected(per_video),
        "bpcer_videos_ci": boot_ci({v: np.array([s]) for v, s in per_video.items()}, rejected),
        **({"bpcer_test_templates": rejected(genuine_templates["score"]),
            "bpcer_test_templates_ci": boot_ci({g: d["score"].to_numpy()
                                                for g, d in genuine_templates.groupby("group")}, rejected)}
           if has_templates else {}),
        "median_score_frames": float(genuine["score"].median()),
        **({"median_score_test_templates": float(genuine_templates["score"].median())} if has_templates else {}),
        "bpcer_frames_by_doc_type": genuine.groupby("doc_type")["score"].apply(rejected).round(3).to_dict(),
        "n_genuine_frames": len(genuine), "n_genuine_videos": int(genuine["video"].nunique()),
    }

    e4b = {}
    for name, forged in [("all", frames[frames["label"] == 1])] + [
            (t, frames[frames["forgery_type"] == t]) for t in ["Inpaint_and_Rewrite", "Crop_and_Replace"]]:
        subset = pd.concat([genuine, forged])
        y, s, g = subset["label"].to_numpy(), subset["score"].to_numpy(), subset["group"].to_numpy()
        e4b[name] = {"auroc": round(auroc(y, s), 3), "auroc_ci": group_bootstrap_auroc(y, s, g),
                     **{k: round(v, 3) for k, v in pad_metrics(y, s, threshold).items()},
                     "field_hit_rate": round(float((forged["top_field"] == forged["field"]).mean()), 3),
                     "n_forged_frames": len(forged), "n_forged_videos": int(forged["video"].nunique())}
        if has_templates:
            tpl = templates[(templates["label"] == 0) | ((templates["forgery_type"] == name) if name != "all"
                                                         else (templates["label"] == 1))]
            e4b[name]["auroc_test_templates"] = round(auroc(tpl["label"], tpl["score"]), 3)

    # control: z-scores of fields that were not altered, forged against genuine; the same on the
    # test templates (no capture difference) shows what to expect without a confound
    def unaltered(table: pd.DataFrame) -> tuple[float, list[float]]:
        rows = [(r.label, z, r.group) for r in table.itertuples()
                for field, z in json.loads(r.z).items() if r.label == 0 or field != r.field]
        control = pd.DataFrame(rows, columns=["label", "z", "group"])
        y, s, g = control["label"].to_numpy(), control["z"].to_numpy(), control["group"].to_numpy()
        return round(auroc(y, s), 3), group_bootstrap_auroc(y, s, g)

    ctrl_auroc, ctrl_ci = unaltered(frames)
    confounded = ctrl_auroc >= CONTROL_RULE["min_auroc"] and ctrl_ci[0] > 0.5
    e4b["control_unaltered_fields"] = {"auroc": ctrl_auroc, "auroc_ci": ctrl_ci,
                                       "dominated_by_capture_difference": bool(confounded)}
    if has_templates:
        tpl_auroc, tpl_ci = unaltered(templates)
        e4b["control_unaltered_fields"].update(auroc_test_templates=tpl_auroc, auroc_test_templates_ci=tpl_ci)
    results = {"E4a": e4a, "E4b": e4b}
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    if not args.summary_only:
        score_all(args)
    print(json.dumps(summarize(), indent=2))


if __name__ == "__main__":
    main()
