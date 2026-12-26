"""Choice of m for field-aware PatchCore on FantasyID (rule in docs/decisions.md, 2026-12-26).

The candidate is the m in {5, 9} with the higher mean AUROC over digital_1 and digital_2 (smaller m on a
tie at three decimals). It replaces m = 1 only if that mean is at least MIN_GAIN higher than for m = 1.
Reported for every m and attack, whatever is selected: AUROC with paired card-bootstrap differences
against m = 1, field hit rate over all forged images, and counts at the cross-fitted thresholds.
Writes results/fantasyid/topm_selection.json and prints Markdown tables.
"""
from __future__ import annotations

import json

import pandas as pd

from src.data.fantasyid_protocol import ATTACK_GROUPS
from src.evaluation.bootstrap import ROOT, paired_bootstrap
from src.evaluation.metrics import auroc
from src.evaluation.resolution_selection import MIN_GAIN, SELECTION_ATTACKS, subset
from src.evaluation.threshold_calibration import cross_fitted, rates
from src.experiments.field_topm_fantasyid import TOP_M, run_dir


def choose(seen: dict[int, float]) -> int:
    """The selected m from the seen-attack mean AUROC of every m."""
    candidates = [m for m in seen if m != 1]
    best = min(candidates, key=lambda m: (-round(seen[m], 3), m))
    return best if seen[best] - seen[1] >= MIN_GAIN else 1


def main() -> None:
    runs = {}
    for m in TOP_M:
        scores = pd.read_csv(run_dir(m) / "test_scores.csv", keep_default_na=False)
        scores["new_threshold"] = cross_fitted(scores, "score", per_template=True)
        runs[m] = scores
    groups = runs[1].set_index("image_path")["card_id"]

    per_attack = {}
    for attack, category in ATTACK_GROUPS.items():
        entry = {"category": category, "used_for_selection": attack in SELECTION_ATTACKS}
        parts = {m: subset(scores, attack).set_index("image_path") for m, scores in runs.items()}
        for m, part in parts.items():
            forged = part[part["label"] == 1]
            hits = [top in altered.split(";") for top, altered in zip(forged["top_field"], forged["altered_fields"])]
            entry[m] = {"auroc": auroc(part["label"], part["score"]), "field_hit_rate_all_forged": sum(hits) / len(hits),
                        **rates(part, "score", part["new_threshold"])}
            if m != 1:
                boot = paired_bootstrap(part[["label", "score"]], parts[1][["label", "score"]], groups, "group")
                entry[m]["minus_m1"] = {"diff": boot["diff_a_minus_b"], "ci": boot["ci_diff"]}
        per_attack[attack] = entry

    seen = {m: sum(per_attack[a][m]["auroc"] for a in SELECTION_ATTACKS) / len(SELECTION_ATTACKS) for m in TOP_M}
    selected = choose(seen)
    digital = runs[1].loc[runs[1]["attack"] == "digital_1", "template"].unique()
    bpcer = {}
    for m, scores in runs.items():
        genuine = scores[(scores["label"] == 0) & scores["template"].isin(digital)]
        bpcer[m] = rates(genuine, "score", genuine["new_threshold"])["bpcer"]
    summary = {"rule": f"best of m = 5, 9 if its mean AUROC on {SELECTION_ATTACKS} is at least {MIN_GAIN} above m = 1",
               "seen_attack_mean_auroc": seen, "selected_m": selected, "bpcer_digital_templates": bpcer,
               "per_attack": per_attack}
    (ROOT / "results" / "fantasyid" / "topm_selection.json").write_text(json.dumps(summary, indent=2))

    print("Seen-attack mean AUROC: " + ", ".join(f"m = {m}: {v:.4f}" for m, v in seen.items()))
    print(f"Selected: m = {selected}")
    print("BPCER on the ten digital-attack templates, cross-fitted thresholds: "
          + ", ".join(f"m = {m}: {v:.3f}" for m, v in bpcer.items()) + "\n")
    print("| Attack | Used for selection | m | AUROC | Difference to m = 1 [95% CI] | Field hit rate "
          "| Caught / forged | Rejected / genuine |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for attack, entry in per_attack.items():
        for m in TOP_M:
            e = entry[m]
            d = e.get("minus_m1")
            difference = f"{d['diff']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]" if d else "-"
            print(f"| {attack} | {'yes' if entry['used_for_selection'] else 'no'} | {m} | {e['auroc']:.3f} | {difference} "
                  f"| {e['field_hit_rate_all_forged']:.2f} | {e['caught']} / {e['n_forged']} "
                  f"| {e['rejected']} / {e['n_genuine']} |")


if __name__ == "__main__":
    main()
