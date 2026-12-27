"""Fit field-aware PatchCore on genuine IDNet cards and choose the examples of the web demo.

160 synthetic cards of one type (Slovak identity card), split by card before scoring:
- reference (60): memory bank and per-field statistics (leave-one-card-out);
- threshold (60): genuine cards the model has not seen, threshold at BPCER 5%;
- test (40): genuine, and the three forgeries that IDNet contains for each of them.
Model settings are the ones reported on FantasyID (384x576, k = 1, m = 9); nothing is tuned here.
The set serves the demo. Its counts are printed as a check and are not a reported result
(docs/decisions.md, 2026-12-27).

Usage (project root):  python -m src.demo.build
Writes data/idnet_demo/ and results/artifacts/field_patchcore_phone/idnet_svk.pt.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.data.datasets import default_transform
from src.demo.idnet import OUT, fetch
from src.evaluation.metrics import threshold_for_bpcer
from src.inference.predictor import ARTIFACT_DIRS, match_training_compression
from src.models.field_patchcore import field_scores, nn_maps, to_map_boxes
from src.models.patchcore import PatchFeatures

TYPE, DOC_TYPE = "SVK", "idnet_svk"
SIZE, TOP_M, MARGIN = (384, 576), 9, 6


class Cards(torch.utils.data.Dataset):
    """Images with the same preparation as in the predictor."""

    def __init__(self, names):
        self.names, self.transform = list(names), default_transform(SIZE)

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        return self.transform(match_training_compression(Image.open(OUT / TYPE / self.names[i]).convert("RGB")))


def batches(model, names, device, batch_size: int = 4):
    for x in DataLoader(Cards(names), batch_size=batch_size):
        yield model(x.to(device)).cpu()


def field_boxes(rows: pd.DataFrame, width: int, height: int) -> dict:
    """Per field, the smallest box that holds its printed value on every reference card, plus a margin."""
    boxes = {}
    for field in rows["boxes"].iloc[0]:
        found = np.array([b[field] for b in rows["boxes"] if field in b])
        x0, y0 = found[:, :2].min(axis=0) - MARGIN
        x1, y1 = found[:, 2:].max(axis=0) + MARGIN
        boxes[field] = (max(int(x0), 0), max(int(y0), 0), min(int(x1), width), min(int(y1), height))
    return boxes


def write_gallery(test: pd.DataFrame) -> None:
    """The examples of the web page, chosen from the scored test cards; every card appears once.

    They are chosen to show how the method works and say nothing about its accuracy: genuine cards that pass,
    forgeries whose edited field is found, with the fewest untouched fields marked beside it, and last one
    forgery that is missed, if there is one.
    """
    genuine = test[test["kind"] == "genuine"]
    test = test[~test["card"].isin(genuine[genuine["flagged"]]["card"])]  # a forgery of these is flagged anyway
    found = test["flagged"] & np.array([top in edited for top, edited in zip(test["top_field"], test["edited"])])
    test = test.assign(extra=[len(set(marked) - set(edited)) for marked, edited in zip(test["marked"], test["edited"])])
    test, found = test.sort_values("extra", kind="stable"), found.loc[test.sort_values("extra", kind="stable").index]
    rewritten = test["kind"] == "rewritten"
    single = test["edited"].str[0]
    plan = [test["kind"] == "genuine", rewritten & found & (single == "birthday"), (test["kind"] == "photo") & found,
            test["kind"] == "genuine", rewritten & found & (single == "personal_num"),
            (test["kind"] == "identity") & found, test["kind"] == "genuine",
            rewritten & found & single.isin(["surname", "expire_date", "card_num"]), (test["kind"] != "genuine") & ~test["flagged"]]
    used, items = set(), []
    for wanted in plan:
        rows = test[wanted & ~test["card"].isin(used)]
        if rows.empty:
            continue
        row = rows.iloc[0]
        used.add(row["card"])
        forged = row["kind"] != "genuine"
        items.append({"id": f"idnet-{len(items) + 1}", "group": "idnet", "doc_type": DOC_TYPE, "forged": bool(forged),
                      "kind": row["kind"], "fields": list(row["edited"]), "image": f"data/idnet_demo/{TYPE}/{row['image']}",
                      "original": f"data/idnet_demo/{TYPE}/{row['card']}_genuine.jpg" if forged else None})
    (OUT / "gallery.json").write_text(json.dumps(items, indent=2), encoding="utf-8")


@torch.no_grad()
def main() -> None:
    index = pd.DataFrame(fetch(TYPE))
    print(index.groupby(["split", "kind"]).size().to_string(), flush=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = PatchFeatures().to(device).eval()
    names = {split: index[index["split"] == split]["image"] for split in ("reference", "threshold", "test")}
    reference = torch.cat([f.half() for f in batches(model, names["reference"], device)]).float()
    n, c, h, w = reference.shape
    memory = reference.permute(0, 2, 3, 1).reshape(-1, c).to(device)
    owner = torch.arange(n, device=device).repeat_interleave(h * w)
    width, height = Image.open(OUT / TYPE / names["reference"].iloc[0]).size
    boxes = to_map_boxes(field_boxes(index[index["split"] == "reference"], width, height), (width, height), (h, w))
    fs = field_scores(nn_maps(reference, memory, owner, list(range(n))), boxes, TOP_M)
    mu, sd = fs.mean(axis=0), fs.std(axis=0) + 1e-8
    del reference
    z = {split: (np.concatenate([field_scores(nn_maps(f, memory), boxes, TOP_M)
                                 for f in batches(model, names[split], device)]) - mu) / sd
         for split in ("threshold", "test")}
    threshold = float(threshold_for_bpcer(z["threshold"].max(axis=1), bpcer=0.05))

    ARTIFACT_DIRS["phone"].mkdir(parents=True, exist_ok=True)
    torch.save({"doc_type": DOC_TYPE, "reference": f"{n} genuine IDNet {TYPE} cards",
                "threshold_rule": f"BPCER 5% on {len(names['threshold'])} unseen genuine cards",
                "memory": memory.half().cpu(), "boxes": boxes, "field_mean": torch.tensor(mu),
                "field_std": torch.tensor(sd), "threshold": threshold, "top_m": TOP_M, "input_size": SIZE,
                "map_size": (h, w), "source_size": (width, height)}, ARTIFACT_DIRS["phone"] / f"{DOC_TYPE}.pt")

    test = index[index["split"] == "test"].reset_index(drop=True)
    test["score"], test["top_field"] = z["test"].max(axis=1), [list(boxes)[j] for j in z["test"].argmax(axis=1)]
    test["flagged"] = test["score"] >= threshold
    test["marked"] = [[f for f, value in zip(boxes, row) if value >= threshold] for row in z["test"]]
    test.drop(columns=["boxes", "member"]).to_json(OUT / "test_scores.json", orient="records", indent=1)
    write_gallery(test)
    print(f"\nThreshold {threshold:.2f}. Demo check, not a reported result:")
    for kind, rows in test.groupby("kind"):
        hit = sum(f and top in edited for f, top, edited in zip(rows["flagged"], rows["top_field"], rows["edited"]))
        print(f"  {kind:<10} flagged {rows['flagged'].sum():>2} of {len(rows)}"
              + (f", an edited field ranked first in {hit}" if kind != "genuine" else ""))


if __name__ == "__main__":
    main()
