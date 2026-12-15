"""Resolution experiment on FantasyID: field-aware PatchCore at 256x384 against 384x576 (docs/decisions.md, 2026-12-15).

Selection uses the seen attacks only (digital_1 and digital_2, the attacks a developer has examples of):
384x576 is selected if its mean pooled out-of-fold AUROC over digital_1 and digital_2 is at least
MIN_GAIN higher than at 256x384; otherwise the frozen 256x384 stays. The unseen attacks (digital_3,
textdiffuser) and facedancer are reported for both resolutions whatever is selected, and are not used
for the choice. Paired card-bootstrap differences (higher minus frozen resolution) for every attack.
Writes results/fantasyid/resolution_selection.json and prints a Markdown table.
"""
from __future__ import annotations

import json

import pandas as pd

from src.data.fantasyid_protocol import ATTACK_GROUPS
from src.evaluation.bootstrap import ROOT, paired_bootstrap
from src.evaluation.metrics import auroc

BASE = ROOT / "results" / "fantasyid" / "field_patchcore"
RUNS = {"256x384": "equal", "384x576": "equal_384x576"}
SELECTION_ATTACKS = ["digital_1", "digital_2"]
MIN_GAIN = 0.01


def subset(scores: pd.DataFrame, attack: str) -> pd.DataFrame:
    forged = scores[scores["attack"] == attack]
    return pd.concat([scores[(scores["label"] == 0) & scores["template"].isin(forged["template"].unique())], forged])


def main() -> None:
    runs = {size: pd.read_csv(BASE / name / "test_scores.csv", keep_default_na=False) for size, name in RUNS.items()}
    groups = runs["256x384"].set_index("image_path")["card_id"]
    results = {}
    for attack, category in ATTACK_GROUPS.items():
        parts = {size: subset(scores, attack).set_index("image_path") for size, scores in runs.items()}
        entry = {"category": category, "used_for_selection": attack in SELECTION_ATTACKS}
        for size, part in parts.items():
            hits = [top in altered.split(";") for top, altered in
                    zip(part.loc[part["label"] == 1, "top_field"], part.loc[part["label"] == 1, "altered_fields"])]
            entry[size] = {"auroc": round(auroc(part["label"], part["score"]), 3),
                           "field_hit_rate_all_forged": round(sum(hits) / len(hits), 3)}
        boot = paired_bootstrap(parts["384x576"][["label", "score"]], parts["256x384"][["label", "score"]], groups,
                                "group")
        entry["difference_384_minus_256"] = {"diff": boot["diff_a_minus_b"], "ci": boot["ci_diff"]}
        results[attack] = entry

    seen = {size: sum(results[a][size]["auroc"] for a in SELECTION_ATTACKS) / len(SELECTION_ATTACKS) for size in RUNS}
    selected = "384x576" if seen["384x576"] - seen["256x384"] >= MIN_GAIN else "256x384"
    summary = {"rule": f"384x576 if mean AUROC on {SELECTION_ATTACKS} is at least {MIN_GAIN} higher",
               "seen_attack_mean_auroc": {k: round(v, 3) for k, v in seen.items()}, "selected": selected,
               "per_attack": results}
    (ROOT / "results" / "fantasyid" / "resolution_selection.json").write_text(json.dumps(summary, indent=2))

    print(f"Seen-attack mean AUROC: 256x384 {seen['256x384']:.3f}, 384x576 {seen['384x576']:.3f} -> selected {selected}\n")
    print("| Attack | Used for selection | AUROC 256x384 | AUROC 384x576 | Difference [95% CI] | Field hit 256 / 384 |")
    print("| --- | --- | --- | --- | --- | --- |")
    for attack, e in results.items():
        d = e["difference_384_minus_256"]
        print(f"| {attack} | {'yes' if e['used_for_selection'] else 'no'} | {e['256x384']['auroc']:.3f} "
              f"| {e['384x576']['auroc']:.3f} | {d['diff']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}] "
              f"| {e['256x384']['field_hit_rate_all_forged']:.2f} / {e['384x576']['field_hit_rate_all_forged']:.2f} |")


if __name__ == "__main__":
    main()
