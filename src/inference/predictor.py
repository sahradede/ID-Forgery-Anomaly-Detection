"""Field-aware PatchCore inference on single document images."""
from __future__ import annotations

import io
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from src.data.datasets import DEFAULT_SIZE, default_transform
from src.models.field_patchcore import field_scores, nn_maps
from src.models.patchcore import PatchFeatures

ROOT = Path(__file__).resolve().parents[2]
# Phone-fitted artifacts (E4c) are used when they exist: a template-fitted model rejects every genuine
# phone capture (E4). FORGERY_ARTIFACTS=templates selects the template-fitted ones.
ARTIFACT_DIRS = {"phone": ROOT / "results" / "artifacts" / "field_patchcore_phone",
                 "templates": ROOT / "results" / "artifacts" / "field_patchcore"}
_choice = os.environ.get("FORGERY_ARTIFACTS")
if _choice is None:
    _choice = "phone" if any(ARTIFACT_DIRS["phone"].glob("*.pt")) else "templates"
ARTIFACT_DIR = ARTIFACT_DIRS[_choice]


def jpeg_q75(image: Image.Image) -> Image.Image:
    """Re-encode once at JPEG quality 75, 4:2:0."""
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, "JPEG", quality=75, subsampling=2)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def match_training_compression(image: Image.Image, fantasyid: bool = False) -> Image.Image:
    """Give the image the compression history of the artifact's training images.

    SIDTD artifacts: two quality-75 compressions (data/sidtd_q75x2). FantasyID artifacts: the image ends
    with three quality-75 compressions, an image already at quality 75 counting as one
    (data/fantasyid_eq, src/data/normalize_jpeg_fantasyid.py).
    """
    if not fantasyid:
        return jpeg_q75(jpeg_q75(image))
    from src.data.normalize_jpeg_fantasyid import TARGET_Q75_STEPS, is_q75
    steps = TARGET_Q75_STEPS - 1 if is_q75(image) else TARGET_Q75_STEPS
    image = image.convert("RGB")
    for _ in range(steps):
        image = jpeg_q75(image)
    return image


class FieldPatchCorePredictor:
    """Loads one artifact per document type on first use and scores single images."""

    def __init__(self, artifact_dir: Path = ARTIFACT_DIR, device: str | None = None):
        self.device = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cpu"))
        self.model = PatchFeatures().to(self.device).eval()
        self.artifact_dir = Path(artifact_dir)
        self._artifacts: dict[str, dict] = {}

    def doc_types(self) -> list[str]:
        return sorted(p.stem for p in self.artifact_dir.glob("*.pt"))

    def _artifact(self, doc_type: str) -> dict:
        if doc_type not in self._artifacts:
            artifact = torch.load(self.artifact_dir / f"{doc_type}.pt", map_location="cpu")
            artifact["memory"] = artifact["memory"].float().to(self.device)
            self._artifacts[doc_type] = artifact
        return self._artifacts[doc_type]

    @torch.no_grad()
    def predict(self, image: Image.Image, doc_type: str) -> dict:
        artifact = self._artifact(doc_type)
        transform = default_transform(tuple(artifact.get("input_size", DEFAULT_SIZE)))
        image = match_training_compression(image, artifact["doc_type"].startswith("fantasyid_"))
        x = transform(image).unsqueeze(0).to(self.device)
        anomaly_map = nn_maps(self.model(x).cpu(), artifact["memory"])[0]  # (h, w)

        raw = field_scores(anomaly_map.unsqueeze(0), artifact["boxes"], artifact.get("top_m", 1))[0]
        z = (raw - artifact["field_mean"].numpy()) / artifact["field_std"].numpy()
        fields = list(artifact["boxes"])
        order = np.argsort(-z)
        score = float(z[order[0]])
        return {
            "doc_type": doc_type,
            "score": score,
            "threshold": artifact["threshold"],
            "suspicious": score >= artifact["threshold"],
            "top_field": fields[order[0]],
            "top_box": artifact["boxes"][fields[order[0]]],
            "boxes": artifact["boxes"],
            "field_scores": {fields[i]: round(float(z[i]), 3) for i in order},
            "anomaly_map": anomaly_map.numpy(),
            "map_size": artifact["map_size"],
        }


def render_overlay(image: Image.Image, result: dict, width: int = 768) -> Image.Image:
    """The document with each field shaded by its z-score and the suspicious field boxed.

    The shading shows what the decision is based on: how unusual each field is compared with
    the same field on genuine documents. Raw patch distances are not shown, because fields that
    vary on every genuine document (face, signature) would dominate them.
    """
    height = round(width * DEFAULT_SIZE[0] / DEFAULT_SIZE[1])
    base = image.convert("RGB").resize((width, height))
    h, w = result["map_size"]
    sx, sy = width / w, height / h

    scale = max(2 * result["threshold"], result["score"], 1e-8)
    alpha = Image.new("L", (width, height), 0)
    draw_alpha = ImageDraw.Draw(alpha)
    for field, z in sorted(result["field_scores"].items(), key=lambda item: item[1]):
        if z <= 0:
            continue
        x0, y0, x1, y1 = result["boxes"][field]
        level = int(170 * min(z / scale, 1.0))
        draw_alpha.rectangle([x0 * sx, y0 * sy, x1 * sx - 1, y1 * sy - 1], fill=level)
    red = Image.new("RGB", (width, height), (215, 38, 30))
    overlay = Image.composite(red, base, alpha)

    if result["suspicious"]:
        x0, y0, x1, y1 = result["top_box"]
        ImageDraw.Draw(overlay).rectangle([x0 * sx, y0 * sy, x1 * sx - 1, y1 * sy - 1],
                                          outline=(20, 20, 20), width=3)
    return overlay


if __name__ == "__main__":
    # Smoke check on held-out esp_id images: phone frames of test videos for the phone-fitted
    # artifact (one frame per video), test templates for the template-fitted one.
    import time

    import pandas as pd

    from src.data.datasets import SIDTD_EQ_DIR, sidtd_rows

    predictor = FieldPatchCorePredictor()
    if ARTIFACT_DIR == ARTIFACT_DIRS["phone"]:
        frames = pd.read_csv(ROOT / "splits" / "sidtd_clips_test.csv")
        sample = frames[(frames["doc_type"] == "esp_id") & (frames["label"] == 0)].groupby("video").head(1)
        paths = [ROOT / "data" / "sidtd_clips" / "files" / n for n in sample["name"]]
        labels, fields = sample["label"].tolist(), sample["field"].tolist()
    else:
        rows = sidtd_rows("test", doc_types=["esp_id"])
        rows = pd.concat([rows[rows["label"] == 0].head(3), rows[rows["label"] == 1].head(4)])
        paths = [SIDTD_EQ_DIR / p for p in rows["image_path"]]
        labels, fields = rows["label"].tolist(), rows["field"].tolist()
    print(f"artifacts: {ARTIFACT_DIR.relative_to(ROOT)}")
    flagged, times = 0, []
    for path, label, field in zip(paths, labels, fields):
        start = time.perf_counter()
        out = predictor.predict(Image.open(path), "esp_id")
        times.append(time.perf_counter() - start)
        flagged += int(out["suspicious"])
        print(f"label {label} | true field {field:<15} | score {out['score']:6.2f} "
              f"(threshold {out['threshold']:.2f}) | suspicious {str(out['suspicious']):<5} | "
              f"top field {out['top_field']:<15} | {times[-1]:.2f} s")
    print(f"{flagged} of {len(paths)} flagged | median time {sorted(times)[len(times) // 2]:.2f} s")
