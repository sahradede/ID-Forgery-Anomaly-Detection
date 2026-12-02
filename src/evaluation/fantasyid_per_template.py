"""Per-template FantasyID results and the Turkish template in detail (experiment E6).

No new model: the out-of-fold scores of the FantasyID protocol (field-aware PatchCore, supervised
baseline with seeds 42, 43, 44) are split by card template. For each template and attack type the
genuine captures of that template are compared with that attack on that template.
Turkish template (turkiye): AUROC with card-bootstrap intervals, the paired difference against each
supervised seed, error rates at the fold thresholds of the field-aware model, and its field hit rate.
Small samples (25 genuine cards per template): intervals are wide and per-template values are descriptive.
Writes results/fantasyid/per_template.csv and results/fantasyid/turkiye.json, prints Markdown tables.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.evaluation.bootstrap import ROOT, paired_bootstrap
from src.evaluation.metrics import auroc
from src.experiments.jpeg_control import group_bootstrap_auroc

SEEDS = [42, 43, 44]
BASE = ROOT / "results" / "fantasyid"


def load() -> tuple[pd.DataFrame, dict[int, pd.DataFrame]]:
    field = pd.read_csv(BASE / "field_patchcore" / "equal" / "test_scores.csv", keep_default_na=False)
    supervised = {s: pd.read_csv(BASE / "baseline" / f"equal_transplanted_s{s}" / "test_scores.csv")
                  for s in SEEDS}
    return field, supervised


def subset(scores: pd.DataFrame, template: str, attack: str) -> pd.DataFrame:
    rows = scores[scores["template"] == template]
    return rows[(rows["label"] == 0) | (rows["attack"] == attack)]


def hit_rate(forged: pd.DataFrame) -> float:
    return float(np.mean([top in altered.split(";") for top, altered in zip(forged["top_field"],
                                                                             forged["altered_fields"])]))


def main() -> None:
    field, supervised = load()
    rows = []
    for (template, attack), _ in field[field["label"] == 1].groupby(["template", "attack"]):
        a = subset(field, template, attack)
        sup = [auroc(subset(supervised[s], template, attack)["label"], subset(supervised[s], template, attack)["score"])
               for s in SEEDS]
        rows.append({"template": template, "attack": attack, "field_aware": round(auroc(a["label"], a["score"]), 3),
                     "supervised_mean": round(float(np.mean(sup)), 3),
                     "supervised_seeds": "/".join(f"{v:.3f}" for v in sup),
                     "field_hit_rate": round(hit_rate(a[a["label"] == 1]), 3),
                     "n_genuine": int((a["label"] == 0).sum()), "n_forged": int((a["label"] == 1).sum())})
    table = pd.DataFrame(rows)
    table.to_csv(BASE / "per_template.csv", index=False)

    groups = field.set_index("image_path")["card_id"]
    turkiye = {}
    for attack in table[table["template"] == "turkiye"]["attack"]:
        a = subset(field, "turkiye", attack)
        forged, genuine = a[a["label"] == 1], a[a["label"] == 0]
        entry = {"field_aware_auroc": round(auroc(a["label"], a["score"]), 3),
                 "field_aware_ci": group_bootstrap_auroc(a["label"].to_numpy(), a["score"].to_numpy(),
                                                         a["card_id"].to_numpy()),
                 "apcer": round(float((forged["score"] < forged["threshold"]).mean()), 3),
                 "bpcer": round(float((genuine["score"] >= genuine["threshold"]).mean()), 3),
                 "field_hit_rate": round(hit_rate(forged), 3),
                 "top_field_of_forgeries": forged["top_field"].value_counts().head(5).to_dict(),
                 "altered_fields": forged["altered_fields"].value_counts().to_dict(),
                 "n_genuine": len(genuine), "n_forged": len(forged), "n_cards": int(a["card_id"].nunique()),
                 "versus_supervised": {}}
        for s in SEEDS:
            b = subset(supervised[s], "turkiye", attack)
            boot = paired_bootstrap(a.set_index("image_path")[["label", "score"]],
                                    b.set_index("image_path")[["label", "score"]], groups, "group")
            entry["versus_supervised"][s] = {k: boot[k] for k in ["auroc_b", "ci_b", "diff_a_minus_b", "ci_diff"]}
        turkiye[attack] = entry
    (BASE / "turkiye.json").write_text(json.dumps(turkiye, indent=2, ensure_ascii=False))

    print("| Template | Attack | Field-aware | Supervised (mean of 3 seeds) | Field hit rate | Genuine / forged |")
    print("| --- | --- | --- | --- | --- | --- |")
    for r in table.itertuples():
        print(f"| {r.template} | {r.attack} | {r.field_aware:.3f} | {r.supervised_mean:.3f} | {r.field_hit_rate:.2f} "
              f"| {r.n_genuine} / {r.n_forged} |")
    print("\nTurkish template:")
    print(json.dumps(turkiye, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
