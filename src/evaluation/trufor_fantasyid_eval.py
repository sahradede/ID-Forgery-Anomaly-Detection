"""TruFor against field-aware PatchCore and the hybrid on FantasyID (docs/decisions.md, 2026-12-16).

Reads results/fantasyid/trufor/{equal,raw}/scores.csv (src/baselines/trufor_fantasyid.py), the field-aware
scores at 384x576 and the hybrid scores of seed 42 (results/fantasyid/hybrid_equal_384x576/scores_s42.csv).
Per attack type (genuine set = the genuine captures of the attack's templates, as everywhere):
- AUROC with card-bootstrap intervals, for both TruFor conditions;
- paired card-bootstrap differences field-aware − TruFor and hybrid − TruFor, on the equalized images;
- APCER/BPCER at TruFor's own 0.5 cut-off (as in the FantasyID paper) and at the cross-fitted threshold
  (BPCER 5% on the genuine captures of the other folds, pooled over templates, as for the hybrid).
Writes results/fantasyid/trufor/comparison.json and prints Markdown tables.
"""
from __future__ import annotations

import json

import pandas as pd

from src.evaluation.bootstrap import ROOT, paired_bootstrap
from src.evaluation.metrics import auroc
from src.evaluation.threshold_calibration import cross_fitted
from src.experiments.jpeg_control import group_bootstrap_auroc

ATTACKS = ["digital_1", "digital_2", "digital_3", "facedancer", "textdiffuserft_bfei"]
BASE = ROOT / "results" / "fantasyid"


def subset_of(scores: pd.DataFrame, attack: str) -> pd.DataFrame:
    forged = scores[scores["attack"] == attack]
    return pd.concat([scores[(scores["label"] == 0) & scores["template"].isin(forged["template"].unique())], forged])


def rates(subset: pd.DataFrame, column: str, threshold) -> dict:
    flagged = subset[column] >= threshold
    return {"apcer": round(float((~flagged[subset["label"] == 1]).mean()), 3),
            "bpcer": round(float(flagged[subset["label"] == 0].mean()), 3)}


def main() -> None:
    ours = pd.read_csv(BASE / "hybrid_equal_384x576" / "scores_s42.csv", keep_default_na=False).set_index("image_path")
    results = {}
    for jpeg in ["equal", "raw"]:
        path = BASE / "trufor" / jpeg / "scores.csv"
        if not path.exists():
            continue
        tru = pd.read_csv(path, keep_default_na=False)
        assert len(tru) == len(ours), f"{jpeg}: {len(tru)} TruFor scores, {len(ours)} images in the protocol"
        tru["threshold"] = cross_fitted(tru, "score", per_template=False)
        tru = tru.set_index("image_path")
        groups = tru["card_id"]
        results[jpeg] = {}
        for attack in ATTACKS:
            sub = subset_of(tru.reset_index(), attack).set_index("image_path")
            entry = {"auroc": round(auroc(sub["label"], sub["score"]), 3),
                     "auroc_ci": group_bootstrap_auroc(sub["label"].to_numpy(), sub["score"].to_numpy(),
                                                       sub["card_id"].to_numpy()),
                     "at_0.5": rates(sub, "score", 0.5), "at_cross_fitted": rates(sub, "score", sub["threshold"])}
            if jpeg == "equal":
                for name, column in [("field_aware", "score"), ("hybrid", "hybrid")]:
                    other = ours.loc[sub.index, ["label", column]].rename(columns={column: "score"})
                    boot = paired_bootstrap(other, sub[["label", "score"]], groups, "group")
                    entry[f"{name}_minus_trufor"] = {"diff": boot["diff_a_minus_b"], "ci": boot["ci_diff"]}
            results[jpeg][attack] = entry
    (BASE / "trufor" / "comparison.json").write_text(json.dumps(results, indent=2))

    for jpeg, table in results.items():
        print(f"\nTruFor, {jpeg} JPEG history")
        print("| Attack | AUROC [95% CI] | APCER / BPCER at 0.5 | APCER / BPCER cross-fitted |"
              + (" Field-aware − TruFor [95% CI] | Hybrid − TruFor [95% CI] |" if jpeg == "equal" else ""))
        print("| --- | --- | --- | --- |" + (" --- | --- |" if jpeg == "equal" else ""))
        for attack, e in table.items():
            cells = [f"{e['auroc']:.3f} [{e['auroc_ci'][0]:.3f}, {e['auroc_ci'][1]:.3f}]",
                     f"{e['at_0.5']['apcer']:.3f} / {e['at_0.5']['bpcer']:.3f}",
                     f"{e['at_cross_fitted']['apcer']:.3f} / {e['at_cross_fitted']['bpcer']:.3f}"]
            if jpeg == "equal":
                cells += [f"{e[k]['diff']:+.3f} [{e[k]['ci'][0]:+.3f}, {e[k]['ci'][1]:+.3f}]"
                          for k in ["field_aware_minus_trufor", "hybrid_minus_trufor"]]
            print(f"| {attack} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
