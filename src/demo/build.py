"""Fit field-aware PatchCore on genuine IDNet cards and choose the examples of the web demo.

Three types: Greek and Azerbaijani passport, Slovak identity card. 160 synthetic cards of each, split by card
before scoring:
- reference (60): memory bank and per-field statistics (leave-one-card-out);
- threshold (60): genuine cards the model has not seen, threshold at BPCER 5%;
- test (40): genuine, and the three forgeries that IDNet contains for each of them.
Model settings are the ones reported on FantasyID (384x576, k = 1, m = 9); nothing is tuned here.
The set serves the demo. Its counts are printed as a check and are not a reported result
(docs/decisions.md, 2026-12-27).

Usage (project root):  python -m src.demo.build
Writes data/idnet_demo/ and results/artifacts/field_patchcore_phone/idnet_<type>.pt. Finished types are skipped.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.data.datasets import default_transform
from src.demo.idnet import OUT, changed_fields, fetch
from src.evaluation.metrics import threshold_for_bpcer
from src.inference.predictor import ARTIFACT_DIRS, match_training_compression
from src.models.field_patchcore import field_scores, nn_maps, to_map_boxes
from src.models.patchcore import PatchFeatures

# order of the examples on the page, different per type so that the position does not give the answer away
EXAMPLES = {"GRC": ["genuine", "rewritten", "photo", "identity"], "AZE": ["identity", "genuine", "photo", "genuine"],
            "SVK": ["rewritten", "photo", "genuine", "identity"]}
# Printed identically on every card of a type. Their leave-one-out spread is almost zero, so the smallest
# difference between two files would count as an anomaly. They say nothing about the holder and are left out.
CONSTANT_FIELDS = {"country", "country_code", "country_code_constant", "place_of_birth", "type", "issue_authority",
                   "issue_authority_line1", "issue_authority_line2"}
# Forged identities to show first: IDNet also fills in names such as "Jane Doe" or "Hermione Granger", or
# letters missing from the typeface, which a viewer would notice without the model.
IDENTITIES = {
    "GRC": ["0106538", "0533606", "0773564", "0233240", "0911083"],
    "AZE": ["0902090", "0035017", "0528379", "0011812", "0556903"],
    "SVK": ["0875270", "0010678", "0533606", "0129239", "0510482"],
}
# Rewritten fields to show first: the new typeface is close to the printed one, so the edit is hard to see.
REWRITTEN = {"GRC": "0721990", "AZE": "", "SVK": "0729294"}
MAIN_FIELDS = ["birthday", "expire_date", "card_num", "personal_num", "surname", "surname_en", "surname_english"]
SIZE, TOP_M, MARGIN = (384, 576), 9, 6


class Cards(torch.utils.data.Dataset):
    """Images with the same preparation as in the predictor."""

    def __init__(self, folder, names):
        self.folder, self.names, self.transform = folder, list(names), default_transform(SIZE)

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        return self.transform(match_training_compression(Image.open(self.folder / self.names[i]).convert("RGB")))


def batches(model, folder, names, device, batch_size: int = 4):
    for x in DataLoader(Cards(folder, names), batch_size=batch_size):
        yield model(x.to(device)).cpu()


def field_boxes(rows: pd.DataFrame, width: int, height: int) -> dict:
    """Per field, the smallest box that holds its printed value on every reference card, plus a margin."""
    boxes = {}
    for field in rows["boxes"].iloc[0]:
        if field in CONSTANT_FIELDS:
            continue
        found = np.array([b[field] for b in rows["boxes"] if field in b])
        x0, y0 = found[:, :2].min(axis=0) - MARGIN
        x1, y1 = found[:, 2:].max(axis=0) + MARGIN
        boxes[field] = (max(int(x0), 0), max(int(y0), 0), min(int(x1), width), min(int(y1), height))
    return boxes


def examples(name: str, test: pd.DataFrame) -> list[dict]:
    """Four examples of one type, chosen from the scored test cards; every card appears once.

    They are chosen to show how the method works and say nothing about its accuracy: a genuine card that
    passes, two text forgeries whose edited field is found, with the fewest untouched fields marked beside
    it, and a replaced photo, missed if there is such a case.
    """
    genuine = test[test["kind"] == "genuine"]
    test = test[~test["card"].isin(genuine[genuine["flagged"]]["card"])].copy()  # these are flagged anyway
    test["found"] = [f and top in edited for f, top, edited in zip(test["flagged"], test["top_field"], test["edited"])]
    test["extra"] = [len(set(marked) - set(edited)) for marked, edited in zip(test["marked"], test["edited"])]
    preferred = [f"generated.photos_v3_{card}" for card in IDENTITIES[name]]
    test["main"] = [card in preferred if kind == "identity"
                    else 2 * card.endswith(f"_{REWRITTEN[name]}") + (edited[:1] != [] and edited[0] in MAIN_FIELDS)
                    for card, kind, edited in zip(test["card"], test["kind"], test["edited"])]
    test = test.sort_values(["extra", "score"], ascending=[True, False], kind="stable")
    used, items = set(preferred), []  # kept for the identity forgery
    for kind in EXAMPLES[name]:
        rows = test[(test["kind"] == kind) & (~test["card"].isin(used) | (kind == "identity"))]
        if kind == "photo":
            rows = rows.sort_values("flagged", kind="stable")
        elif kind != "genuine":
            rows = rows[rows["found"]].sort_values("main", ascending=False, kind="stable")
        if rows.empty:
            print(f"{name}: no {kind} example of this kind, left out")
            continue
        row = rows.iloc[0]
        used.add(row["card"])
        forged, folder = kind != "genuine", f"data/idnet_demo/{name}"
        items.append({"id": f"{name.lower()}-{len(items) + 1}", "doc_type": f"idnet_{name.lower()}", "forged": forged,
                      "kind": kind, "fields": list(row["edited"]), "image": f"{folder}/{row['image']}",
                      "original": f"{folder}/{row['card']}_genuine.jpg" if forged else None})
    return items


@torch.no_grad()
def fit(name: str, model, device) -> None:
    """Fit one type, save its model and the scores of its test cards."""
    folder, doc_type = OUT / name, f"idnet_{name.lower()}"
    index = pd.DataFrame(fetch(name))
    index = index[index["kind"].isin(EXAMPLES[name])].copy()
    index["edited"] = [changed_fields(folder / f"{row.card}_genuine.jpg", folder / row.image, row.boxes)
                       if row.kind in ("identity", "photo") else row.edited for row in index.itertuples()]
    index["edited"] = [[f for f in edited if f not in CONSTANT_FIELDS] for edited in index["edited"]]
    index = index[(index["kind"] == "genuine") | (index["edited"].str.len() > 0)]  # edits of the fields that are used
    names = {split: index[index["split"] == split]["image"] for split in ("reference", "threshold", "test")}
    reference = torch.cat([f.half() for f in batches(model, folder, names["reference"], device)]).float()
    n, c, h, w = reference.shape
    memory = reference.permute(0, 2, 3, 1).reshape(-1, c).to(device)
    owner = torch.arange(n, device=device).repeat_interleave(h * w)
    width, height = Image.open(folder / names["reference"].iloc[0]).size
    boxes = to_map_boxes(field_boxes(index[index["split"] == "reference"], width, height), (width, height), (h, w))
    fs = field_scores(nn_maps(reference, memory, owner, list(range(n))), boxes, TOP_M)
    mu, sd = fs.mean(axis=0), fs.std(axis=0) + 1e-8
    del reference
    z = {split: (np.concatenate([field_scores(nn_maps(f, memory), boxes, TOP_M)
                                 for f in batches(model, folder, names[split], device)]) - mu) / sd
         for split in ("threshold", "test")}
    threshold = float(threshold_for_bpcer(z["threshold"].max(axis=1), bpcer=0.05))

    test = index[index["split"] == "test"].reset_index(drop=True)
    test["score"], test["top_field"] = z["test"].max(axis=1), [list(boxes)[j] for j in z["test"].argmax(axis=1)]
    test["flagged"] = test["score"] >= threshold
    test["marked"] = [[f for f, value in zip(boxes, row) if value >= threshold] for row in z["test"]]
    test["scores"] = [dict(zip(boxes, map(float, row))) for row in z["test"]]
    print(f"{name}: threshold {threshold:.2f}. Demo check, not a reported result:")
    for kind, rows in test.groupby("kind"):
        marked = sum(bool(set(m) & set(e)) for m, e in zip(rows["marked"], rows["edited"]))
        wrong = sum(bool(set(m) - set(e)) for m, e in zip(rows["marked"], rows["edited"]))
        print(f"  {kind:<10} flagged {rows['flagged'].sum():>2} of {len(rows)}"
              + (f", an edited field marked in {marked}, an untouched one in {wrong}" if kind != "genuine" else ""), flush=True)

    ARTIFACT_DIRS["phone"].mkdir(parents=True, exist_ok=True)
    torch.save({"doc_type": doc_type, "reference": f"{n} genuine IDNet {name} cards",
                "threshold_rule": f"BPCER 5% on {len(names['threshold'])} unseen genuine cards",
                "memory": memory.half().cpu(), "boxes": boxes, "field_mean": torch.tensor(mu),
                "field_std": torch.tensor(sd), "threshold": threshold, "top_m": TOP_M, "input_size": SIZE,
                "map_size": (h, w), "source_size": (width, height)}, ARTIFACT_DIRS["phone"] / f"{doc_type}.pt")
    test.drop(columns=["boxes", "member"]).to_json(OUT / f"{name}_scores.json", orient="records", indent=1)


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model, items = PatchFeatures().to(device).eval(), []
    for name in EXAMPLES:
        scores = OUT / f"{name}_scores.json"
        if scores.exists():
            print(f"{name}: already done", flush=True)
        else:
            fit(name, model, device)
        items += examples(name, pd.read_json(scores))
    (OUT / "gallery.json").write_text(json.dumps(items, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
