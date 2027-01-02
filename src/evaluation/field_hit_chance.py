"""Chance level of the field hit rate on FantasyID.

A hit means that the field suggested by the field-aware model is one of the altered fields. An attack that alters
many fields is easier to hit, so the rate is compared with picking one of the template's fields at random:
expected hit = altered fields of the image / fields of its template. Reads saved predictions and annotations only.
Writes results/fantasyid/field_hit_chance.json, prints Markdown.
"""
from __future__ import annotations

import json
from collections import Counter

import numpy as np
import pandas as pd

from src.evaluation.pooled_systems import BASE, load
from src.evaluation.three_source import add_three
from src.evaluation.threshold_calibration import ATTACKS

ANNOTATIONS = BASE.parents[1] / "data" / "fantasyid" / "FantasyID"
HPO = BASE.parent / "hpo" / "fantasyid_cv"


def template_fields(image_paths) -> set[str]:
    """Field keys as in src/data/fantasyid_protocol.read_regions: a repeated name gets _2, _3, ..."""
    keys = set()
    for path in image_paths:
        regions = json.loads((ANNOTATIONS / path).with_suffix(".json").read_text(encoding="utf-8"))["regions"]
        names = Counter(r["region_attributes"]["field_name"] for r in regions
                        if r["shape_attributes"].get("name") == "rect"
                        and r["region_attributes"].get("region_provenance") != "altered")
        keys |= {name if i == 0 else f"{name}_{i + 1}" for name, n in names.items() for i in range(n)}
    return keys


def main() -> None:
    scores = add_three(load(42))
    fields = {t: template_fields(g["image_path"]) for t, g in scores[scores["label"] == 0].groupby("template")}
    forged = scores[scores["label"] == 1].copy()
    altered = [set(a.split(";")) & fields[t] for a, t in zip(forged["altered_fields"], forged["template"])]
    forged["n_altered"], forged["n_fields"] = [len(a) for a in altered], forged["template"].map(lambda t: len(fields[t]))
    forged["chance"] = forged["n_altered"] / forged["n_fields"]
    nested = pd.concat([pd.read_csv(HPO / f"test_{k}.csv", keep_default_na=False) for k in range(5)]).set_index("image_path")
    forged["nested_field"] = forged["image_path"].map(nested["selected_field"])
    forged["nested_hit"] = [f in a.split(";") for f, a in zip(forged["nested_field"], forged["altered_fields"])]
    groups = {"all": forged, **{a: forged[forged["attack"] == a] for a in ATTACKS},
              "caught by the hybrid": forged[forged["Hybrid flag"]],
              "caught by the three-source decision": forged[forged["Three-source flag"]]}
    rng, out = np.random.default_rng(42), {}
    print("| Forgeries | n | Altered / template fields (mean) | Random choice | Hit, selected by inner validation | Hit, m = 9 | "
          "m = 9 minus random [95% CI] |\n|" + " --- |" * 7)
    for name, g in groups.items():
        per_card = g.assign(d=g["hit"] - g["chance"]).groupby("card_id")["d"].agg(["sum", "size"]).to_numpy()
        pick = rng.integers(0, len(per_card), (1000, len(per_card)))
        ci = np.percentile(per_card[pick, 0].sum(1) / per_card[pick, 1].sum(1), [2.5, 97.5])
        out[name] = {"n": len(g), "altered": g["n_altered"].mean(), "fields": g["n_fields"].mean(), "chance": g["chance"].mean(),
                     "nested_hit": g["nested_hit"].mean(), "hit": g["hit"].mean(), "excess_ci": ci.tolist()}
        e = out[name]
        print(f"| {name} | {e['n']:,} | {e['altered']:.1f} / {e['fields']:.1f} | {e['chance']:.1%} | {e['nested_hit']:.1%} | "
              f"{e['hit']:.1%} | +{(e['hit'] - e['chance']) * 100:.1f} [{ci[0] * 100:.1f}, {ci[1] * 100:.1f}] points |")
    (BASE / "field_hit_chance.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
