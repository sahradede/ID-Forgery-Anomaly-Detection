"""Cross-fitted threshold calibration on FantasyID (docs/decisions.md, 2026-12-16), from saved scores.

The threshold of the model for evaluation fold f is set at BPCER 5% on the genuine test captures of the
other evaluation folds, each scored by the model of its own fold (which never saw those cards). Nothing
of fold f and no attack enters the threshold of fold f.
- field-aware PatchCore: per template (genuine captures of the same template in the other folds);
- supervised and hybrid: pooled over the templates (one threshold per fold model and seed).
Both the old and the new thresholds are reported: BPCER, APCER and counts per attack type, and the
pooled BPCER on the ten digital-attack templates that decides the rule.
Input: results/fantasyid/<run>/scores_s<seed>.csv (default run hybrid_equal_384x576).
Writes results/fantasyid/threshold_calibration_<run>.csv and .json, and prints Markdown tables.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.metrics import threshold_for_bpcer

ROOT = Path(__file__).resolve().parents[2]
SEEDS = [42, 43, 44]
ATTACKS = ["digital_1", "digital_2", "digital_3", "facedancer", "textdiffuserft_bfei"]
MODELS = {"field_aware": ("score", "threshold", True),
          "supervised": ("logit", "supervised_threshold", False),
          "hybrid": ("hybrid", "hybrid_threshold", False)}


def cross_fitted(scores: pd.DataFrame, column: str, per_template: bool) -> pd.Series:
    """Threshold for every row from the genuine rows of the other evaluation folds."""
    genuine = scores[scores["label"] == 0]
    result = pd.Series(np.nan, index=scores.index)
    groups = scores.groupby(["template", "eval_fold"] if per_template else ["eval_fold"])
    for key, rows in groups:
        template, fold = (key if per_template else (None, key[0]))
        reference = genuine[genuine["eval_fold"] != fold]
        if per_template:
            reference = reference[reference["template"] == template]
        result[rows.index] = threshold_for_bpcer(reference[column], bpcer=0.05)
    return result


def rates(subset: pd.DataFrame, column: str, threshold) -> dict:
    flagged = subset[column] >= threshold
    forged, genuine = subset["label"] == 1, subset["label"] == 0
    return {"caught": int((flagged & forged).sum()), "n_forged": int(forged.sum()),
            "rejected": int((flagged & genuine).sum()), "n_genuine": int(genuine.sum()),
            "apcer": round(float((~flagged[forged]).mean()), 3) if forged.any() else None,
            "bpcer": round(float(flagged[genuine].mean()), 3)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="hybrid_equal_384x576")
    args = parser.parse_args()
    rows, decision = [], {}
    for seed in SEEDS:
        scores = pd.read_csv(ROOT / "results" / "fantasyid" / args.run / f"scores_s{seed}.csv", keep_default_na=False)
        for name, (column, old, per_template) in MODELS.items():
            scores[f"{name}_new_threshold"] = cross_fitted(scores, column, per_template)
        digital = scores["template"].isin(scores.loc[scores["attack"] == "digital_1", "template"].unique())
        genuine_digital = scores[digital & (scores["label"] == 0)]
        for name, (column, old, _) in MODELS.items():
            if name == "field_aware" and seed != SEEDS[0]:
                continue
            decision[f"{name}_s{seed}"] = {
                "old": rates(genuine_digital, column, genuine_digital[old])["bpcer"],
                "new": rates(genuine_digital, column, genuine_digital[f"{name}_new_threshold"])["bpcer"]}
            for attack in ATTACKS:
                forged = scores[scores["attack"] == attack]
                subset = pd.concat([scores[(scores["label"] == 0) & scores["template"].isin(forged["template"].unique())],
                                    forged])
                for rule, threshold in [("old", subset[old]), ("new", subset[f"{name}_new_threshold"])]:
                    rows.append({"model": name, "seed": "-" if name == "field_aware" else seed, "attack": attack,
                                 "rule": rule, **rates(subset, column, threshold)})
    table = pd.DataFrame(rows)
    fa = decision[f"field_aware_s{SEEDS[0]}"]
    decision["new_rule_selected"] = bool(abs(fa["new"] - 0.05) < abs(fa["old"] - 0.05))
    out = ROOT / "results" / "fantasyid"
    table.to_csv(out / f"threshold_calibration_{args.run}.csv", index=False)
    (out / f"threshold_calibration_{args.run}.json").write_text(json.dumps(decision, indent=2))

    print("BPCER on the genuine captures of the ten digital-attack templates (old -> new):")
    for key, value in decision.items():
        if key != "new_rule_selected":
            print(f"- {key}: {value['old']:.3f} -> {value['new']:.3f}")
    print(f"New rule selected: {decision['new_rule_selected']}\n")
    print("| Model | Seed | Attack | Old: caught / forged, rejected / genuine | New: caught / forged, rejected / genuine |")
    print("| --- | --- | --- | --- | --- |")
    for (model, seed, attack), g in table.groupby(["model", "seed", "attack"], sort=False):
        o, n = g[g["rule"] == "old"].iloc[0], g[g["rule"] == "new"].iloc[0]
        print(f"| {model} | {seed} | {attack} | {o.caught} / {o.n_forged}, {o.rejected} / {o.n_genuine} "
              f"| {n.caught} / {n.n_forged}, {n.rejected} / {n.n_genuine} |")


if __name__ == "__main__":
    main()
