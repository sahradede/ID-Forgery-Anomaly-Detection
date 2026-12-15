"""FantasyID evaluation protocol shared by the one-class and supervised experiments.

- Folds: card-grouped, 5 per template (splits/fantasyid_index.csv). Cards that only appear as
  attacks (fold -1) get an evaluation fold here, round-robin per template, so that every test
  image is scored exactly once. They have no genuine image, so they never enter training.
- Field boxes: read from the per-image annotations (entries that are not "altered"), normalized
  by the image size so that captures from different devices share one coordinate frame.
  Duplicate field names (two face regions) get keys face, face_2, ... ordered left to right.
- Altered fields of an attack image (for the field hit rate) are matched to those keys by overlap.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.data.datasets import FANTASY_DIR, SPLITS_DIR

N_FOLDS = 5
SEEN_BY_SUPERVISED = ["digital_1", "digital_2"]
ATTACK_GROUPS = {
    # FantasyID's own categories (README): attack type and card design relative to its train set
    "digital_1": "seen attack, seen design",
    "digital_2": "seen attack, seen design",
    "digital_3": "unseen attack, seen design",
    "facedancer": "seen attack, unseen design",
    "textdiffuserft_bfei": "unseen attack, unseen design",
}


def fantasyid_eval_index(n_folds: int = N_FOLDS, seed: int = 42) -> pd.DataFrame:
    """The FantasyID index with an `eval_fold` column for every image."""
    df = pd.read_csv(SPLITS_DIR / "fantasyid_index.csv")
    rng = np.random.default_rng(seed)
    extra = {}
    for template, group in df[df["fold"] < 0].groupby("template"):
        cards = sorted(group["card_id"].unique())
        rng.shuffle(cards)
        extra.update({card: i % n_folds for i, card in enumerate(cards)})
    df["eval_fold"] = df["fold"].where(df["fold"] >= 0, df["card_id"].map(extra)).astype(int)
    return df


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


@lru_cache(maxsize=None)
def read_regions(image_path: str) -> tuple[dict, frozenset]:
    """Normalized field boxes (key -> x0, y0, x1, y1) and the keys of altered fields."""
    json_path = (FANTASY_DIR / image_path).with_suffix(".json")
    data = json.loads(json_path.read_text(encoding="utf-8"))
    width, height = Image.open(FANTASY_DIR / image_path).size

    def norm(shape):
        return (shape["x"] / width, shape["y"] / height,
                (shape["x"] + shape["width"]) / width, (shape["y"] + shape["height"]) / height)

    originals, altered = [], []
    for region in data.get("regions", []):
        shape, attrs = region["shape_attributes"], region["region_attributes"]
        if shape.get("name") != "rect":
            continue
        entry = (attrs["field_name"], norm(shape))
        (altered if attrs.get("region_provenance") == "altered" else originals).append(entry)

    boxes: dict[str, tuple] = {}
    for name in sorted({n for n, _ in originals}):
        same = sorted((b for n, b in originals if n == name), key=lambda b: b[0])
        for i, box in enumerate(same):
            boxes[name if i == 0 else f"{name}_{i + 1}"] = box

    altered_keys = set()
    for name, box in altered:
        # same field name first; otherwise the field whose box it overlaps (names can differ,
        # e.g. an altered "name_other" region drawn on the "surname" field)
        same = [k for k in boxes if k == name or k.startswith(f"{name}_")]
        best = max(same, key=lambda k: _iou(boxes[k], box), default=None)
        if best is None or _iou(boxes[best], box) <= 0.3:
            best = max(boxes, key=lambda k: _iou(boxes[k], box), default=None)
        altered_keys.add(best if best is not None and _iou(boxes[best], box) > 0.3 else name)
    return boxes, frozenset(altered_keys)


def union_layout(image_paths) -> dict:
    """Union of the normalized boxes of each field over the given images."""
    layout: dict[str, list] = {}
    for path in image_paths:
        for key, box in read_regions(path)[0].items():
            if key in layout:
                old = layout[key]
                box = (min(old[0], box[0]), min(old[1], box[1]), max(old[2], box[2]), max(old[3], box[3]))
            layout[key] = box
    return layout


FIELD_MARGIN = 0.03  # fraction of the image width/height added around each altered field


def paste_altered_fields(target: np.ndarray, source: np.ndarray, image_path: str,
                         margin: float = FIELD_MARGIN) -> np.ndarray:
    """Copy the pixels of the altered fields of `image_path` (plus a margin) from source into target."""
    if target.shape != source.shape:
        raise ValueError(f"{image_path}: attack and genuine capture differ in size")
    h, w = target.shape[:2]
    boxes, altered = read_regions(image_path)
    for key in altered:
        if key not in boxes:
            continue
        x0, y0, x1, y1 = boxes[key]
        ys = slice(max(0, int((y0 - margin) * h)), min(h, int(np.ceil((y1 + margin) * h))))
        xs = slice(max(0, int((x0 - margin) * w)), min(w, int(np.ceil((x1 + margin) * w))))
        target[ys, xs] = source[ys, xs]
    return target


def with_genuine_pair(rows: pd.DataFrame, index: pd.DataFrame) -> pd.DataFrame:
    """Add `genuine_path`: the genuine capture of the same card on the same device (attacks only)."""
    genuine = index[index["label"] == 0].set_index(["card_id", "device"])["image_path"]
    paths = [genuine.get((c, d)) if label == 1 else None
             for c, d, label in zip(rows["card_id"], rows["device"], rows["label"])]
    return rows.assign(genuine_path=paths)


def same_size_as_genuine(rows: pd.DataFrame, root: Path) -> list[bool]:
    """True for genuine rows and for attacks whose genuine_path exists and has the attack's image size.

    In FantasyID three digital_2 attacks (card chinese-001_03, all three devices) are a few pixels
    larger or smaller than their genuine capture; their fields cannot be copied between the two.
    """
    return [label == 0 or (isinstance(g, str) and Image.open(root / p).size == Image.open(root / g).size)
            for label, p, g in zip(rows["label"], rows["image_path"], rows["genuine_path"])]
