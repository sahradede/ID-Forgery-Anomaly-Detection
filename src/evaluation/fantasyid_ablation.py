"""Field-aware PatchCore against one-class baselines without fields on FantasyID (docs/decisions.md, 2026-12-02).

plain PatchCore: same memory bank, largest patch distance in the whole image (results/fantasyid/
field_patchcore/equal_loo, column plain_score); PaDiM: src/models/padim.py (results/padim/fantasyid).
Per attack type: AUROC with card-bootstrap intervals, APCER/BPCER at each model's own thresholds, and
paired card-bootstrap differences of field-aware PatchCore against each baseline.
Writes results/fantasyid/ablation.json and prints a Markdown table.
"""
from __future__ import annotations

import json

import pandas as pd

from src.data.fantasyid_protocol import ATTACK_GROUPS
from src.evaluation.bootstrap import ROOT, paired_bootstrap
from src.evaluation.metrics import auroc
from src.experiments.jpeg_control import group_bootstrap_auroc

BASE = ROOT / "results"


def main() -> None:
    field = pd.read_csv(BASE / "fantasyid" / "field_patchcore" / "equal_loo" / "test_scores.csv", keep_default_na=False)
    padim = pd.read_csv(BASE / "padim" / "fantasyid" / "test_scores.csv", keep_default_na=False).set_index("image_path")
    field["padim_score"] = padim.loc[field["image_path"], "score"].to_numpy()
    field["padim_threshold"] = padim.loc[field["image_path"], "threshold"].to_numpy()
    groups = field.set_index("image_path")["card_id"]
    models = {"field_aware": ("score", "threshold"), "plain_patchcore": ("plain_score", "plain_threshold"),
              "padim": ("padim_score", "padim_threshold")}
    results = {}
    for attack, category in ATTACK_GROUPS.items():
        forged = field[field["attack"] == attack]
        subset = pd.concat([field[(field["label"] == 0) & field["template"].isin(forged["template"].unique())], forged])
        entry = {"category": category}
        for name, (column, threshold) in models.items():
            rejected = subset[column] >= subset[threshold]
            entry[name] = {"auroc": round(auroc(subset["label"], subset[column]), 3),
                           "auroc_ci": group_bootstrap_auroc(subset["label"].to_numpy(), subset[column].to_numpy(),
                                                             subset["card_id"].to_numpy()),
                           "apcer": round(float((~rejected[subset["label"] == 1]).mean()), 3),
                           "bpcer": round(float(rejected[subset["label"] == 0].mean()), 3)}
        indexed = subset.set_index("image_path")
        for name in ["plain_patchcore", "padim"]:
            boot = paired_bootstrap(indexed[["label", "score"]],
                                    indexed[["label", models[name][0]]].rename(columns={models[name][0]: "score"}),
                                    groups, "group")
            entry[f"field_aware_minus_{name}"] = {"diff": boot["diff_a_minus_b"], "ci": boot["ci_diff"]}
        results[attack] = entry
    (BASE / "fantasyid" / "ablation.json").write_text(json.dumps(results, indent=2))

    print("| Attack | Field-aware | Plain PatchCore | PaDiM | Field-aware − plain [95% CI] | Field-aware − PaDiM [95% CI] |")
    print("| --- | --- | --- | --- | --- | --- |")
    for attack, e in results.items():
        cells = [f"{e[m]['auroc']:.3f} [{e[m]['auroc_ci'][0]:.3f}, {e[m]['auroc_ci'][1]:.3f}]" for m in models]
        diffs = [f"{e[k]['diff']:+.3f} [{e[k]['ci'][0]:+.3f}, {e[k]['ci'][1]:+.3f}]"
                 for k in ["field_aware_minus_plain_patchcore", "field_aware_minus_padim"]]
        print(f"| {attack} | " + " | ".join(cells + diffs) + " |")


if __name__ == "__main__":
    main()
