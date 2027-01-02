"""Three-source decision on FantasyID: max(supervised, field-aware, TruFor) (docs/decisions.md, 2027-01-02).

The rule was written down before this script was run. Reads saved scores only. Also splits the pooled result
into seen and unseen attacks and counts how often the field suggested by the field-aware arm is an altered
one among the forgeries each system catches. Writes results/fantasyid/three_source.json, prints Markdown.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.evaluation.metrics import auroc
from src.evaluation.pooled_systems import BASE, load
from src.evaluation.threshold_calibration import ATTACKS, SEEDS, cross_fitted

SYSTEMS = {"Field-aware": "score", "Supervised": "z_supervised", "Hybrid": "hybrid", "TruFor": "trufor",
           "Three-source": "three", "Supervised + TruFor": "supervised_trufor", "Field-aware + TruFor": "field_trufor"}
GROUPS = {"all": ATTACKS, "seen (digital_1, digital_2)": ATTACKS[:2],
          "unseen text (digital_3, textdiffuser)": [ATTACKS[2], ATTACKS[4]], "facedancer": [ATTACKS[3]]}


def add_three(scores: pd.DataFrame) -> pd.DataFrame:
    p = scores["trufor"].clip(1e-6, 1 - 1e-6)
    logit, z = np.log(p / (1 - p)), pd.Series(np.nan, index=scores.index)
    for fold in scores["eval_fold"].unique():
        reference = logit[(scores["label"] == 0) & (scores["eval_fold"] != fold)]
        rows = scores["eval_fold"] == fold
        z[rows] = (logit[rows] - reference.mean()) / reference.std()
    scores["three"] = np.maximum(scores["hybrid"], z)
    scores["supervised_trufor"] = np.maximum(scores["z_supervised"], z)  # ablations, added after the main result
    scores["field_trufor"] = np.maximum(scores["z_field"], z)
    for name, column in SYSTEMS.items():
        scores[f"{name} flag"] = scores[column] >= cross_fitted(scores, column, name == "Field-aware")
    hit = [str(top) in str(altered).split(";") for top, altered in zip(scores["top_field"], scores["altered_fields"])]
    scores["hit"] = hit
    return scores


def part(scores: pd.DataFrame, attacks: list[str]) -> pd.DataFrame:
    """Forgeries of the attacks and the genuine captures of their templates."""
    forged = scores["attack"].isin(attacks)
    return scores[forged | ((scores["label"] == 0) & scores["template"].isin(scores.loc[forged, "template"].unique()))]


def summary(rows: pd.DataFrame, name: str) -> dict:
    forged, flagged = rows["label"].to_numpy() == 1, rows[f"{name} flag"].to_numpy()
    caught, rejected = int((forged & flagged).sum()), int((~forged & flagged).sum())
    return {"auroc": float(auroc(rows["label"], rows[SYSTEMS[name]])), "caught": caught, "n_forged": int(forged.sum()),
            "recall": caught / forged.sum(), "false_alarms": rejected, "n_genuine": int((~forged).sum()),
            "bpcer": rejected / (~forged).sum(), "precision": caught / max(1, caught + rejected),
            "f1": 2 * caught / (caught + rejected + forged.sum()),
            "altered_field_among_caught": float(rows.loc[forged & flagged, "hit"].mean()) if caught else None}


def bootstrap(scores: pd.DataFrame, attacks: list[str], n_boot: int = 1000) -> dict:
    rows = part(scores, attacks)
    members = [np.where(rows["card_id"] == card)[0] for card in rows["card_id"].unique()]
    rng, draws = np.random.default_rng(42), []
    while len(draws) < n_boot:
        sample = rows.iloc[np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])]
        if sample["label"].nunique() == 2:
            draws.append({name: summary(sample, name) for name in SYSTEMS})
    ci = lambda values: np.percentile(values, [2.5, 97.5]).round(4).tolist()
    result = {name: {k: ci([d[name][k] for d in draws]) for k in ("auroc", "recall", "bpcer")} for name in SYSTEMS}
    for other in ("Hybrid", "TruFor", "Supervised + TruFor", "Field-aware + TruFor"):
        result[f"Three-source - {other}"] = {k: ci([d["Three-source"][k] - d[other][k] for d in draws])
                                             for k in ("auroc", "recall", "bpcer")}
    return result


def main() -> None:
    results = {"summary": {}, "intervals": {}}
    for seed in SEEDS:
        scores = add_three(load(seed))
        for group, attacks in {**GROUPS, **{a: [a] for a in ATTACKS}}.items():
            rows = part(scores, attacks)
            results["summary"][f"{seed} | {group}"] = {name: summary(rows, name) for name in SYSTEMS}
            if seed == SEEDS[0]:
                results["intervals"][group] = bootstrap(scores, attacks)
    (BASE / "three_source.json").write_text(json.dumps(results, indent=2))
    for key, entry in results["summary"].items():
        print(f"\n{key}\n| | AUROC | Caught | Recall | False alarms | BPCER | Precision | F1 | Altered field among caught |\n|" + " --- |" * 9)
        for name, e in entry.items():
            print(f"| {name} | {e['auroc']:.3f} | {e['caught']} / {e['n_forged']} | {e['recall']:.3f} | {e['false_alarms']} / {e['n_genuine']} | "
                  f"{e['bpcer']:.3f} | {e['precision']:.3f} | {e['f1']:.3f} | {e['altered_field_among_caught'] or 0:.3f} |")
    for group, entry in results["intervals"].items():
        print(group, json.dumps(entry))


if __name__ == "__main__":
    main()
