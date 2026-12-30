"""Do fields printed identically on every card drive the SIDTD results? (check of 2026-12-30)

A field is constant if its annotated text is the same on all genuine documents of a type ("SRB", "P").
No model is run: the document score is the largest field z-score, so it is recomputed from the saved field
z-scores without the constant fields. Differences: bootstrap over linked source groups, 2,000 replicates.
Needs data/sidtd (annotations) and results/sidtd_clips/template_scores.csv; prints a Markdown table.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.evaluation.bootstrap import ROOT
from src.evaluation.metrics import auroc


def constant_fields(annotation: dict) -> set[str]:
    """Fields with one non-empty value over all images of a VIA annotation file."""
    values: dict[str, set] = {}
    for image in annotation["_via_img_metadata"].values():
        for region in image["regions"]:
            attributes = region["region_attributes"]
            values.setdefault(attributes.get("field_name"), set()).add(attributes.get("value") or "")
    return {field for field, found in values.items() if len(found) == 1 and "" not in found}


def main() -> None:
    folder = ROOT / "data" / "sidtd" / "templates" / "Annotations" / "reals"
    constant = {p.stem: constant_fields(json.loads(p.read_text(encoding="utf-8"))) for p in sorted(folder.glob("*.json"))}
    rows = pd.read_csv(ROOT / "results" / "sidtd_clips" / "template_scores.csv")
    z = rows["z"].map(json.loads)
    rows["without"] = [max(v for f, v in scores.items() if f not in constant[t]) for scores, t in zip(z, rows["doc_type"])]
    rows["constant_edit"] = [field in constant[t] for field, t in zip(rows["field"], rows["doc_type"])]
    print({t: sorted(fields) for t, fields in constant.items() if fields})

    forged = rows["label"] == 1
    subsets = {"Inpaint & Rewrite": rows["forgery_type"] == "Inpaint_and_Rewrite",
               "Crop & Replace": rows["forgery_type"] == "Crop_and_Replace", "All": forged,
               "All, altered field constant": forged & rows["constant_edit"],
               "All, altered field varies": forged & ~rows["constant_edit"]}
    print("| Forgeries | n | All fields | Without constant fields | Difference [95% CI] |\n| --- | --- | --- | --- | --- |")
    for name, chosen in subsets.items():
        part = rows[~forged | chosen]
        full, reduced = auroc(part["label"], part["score"]), auroc(part["label"], part["without"])
        groups = [g for _, g in part.groupby("group")]
        rng, differences = np.random.default_rng(42), []
        for _ in range(2000):
            sample = pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))])
            if sample["label"].nunique() == 2:
                differences.append(auroc(sample["label"], sample["without"]) - auroc(sample["label"], sample["score"]))
        low, high = np.percentile(differences, [2.5, 97.5])
        print(f"| {name} | {int(chosen.sum())} | {full:.3f} | {reduced:.3f} | {reduced - full:+.3f} [{low:+.3f}, {high:+.3f}] |")


if __name__ == "__main__":
    main()
