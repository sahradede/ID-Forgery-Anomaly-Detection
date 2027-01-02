"""One decision for all attacks: pooled results of the compared systems on FantasyID (2027-01-02).

The other tables are split by attack type. Here every image gets one decision, without knowing the attack:
all 3,284 images are pooled and each system uses its cross-fitted threshold (5% BPCER target on the genuine
captures of the other evaluation folds). No model is run; only saved scores are read.
Scores of the supervised model are standardised per fold (z_supervised), so that folds can be pooled.
Intervals: 1,000 bootstrap samples of cards. Writes results/fantasyid/pooled_systems.json, prints Markdown.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.evaluation.bootstrap import ROOT
from src.evaluation.metrics import auroc
from src.evaluation.threshold_calibration import SEEDS, cross_fitted

BASE = ROOT / "results" / "fantasyid"
RUN = "hybrid_equal_384x576_m9"
SYSTEMS = {"Field-aware, m = 9": ("score", True), "Supervised": ("z_supervised", False),
           "Hybrid, m = 9": ("hybrid", False), "TruFor": ("trufor", False)}


def load(seed: int) -> pd.DataFrame:
    scores = pd.read_csv(BASE / RUN / f"scores_s{seed}.csv", keep_default_na=False).set_index("image_path")
    trufor = pd.read_csv(BASE / "trufor" / "equal" / "scores.csv", keep_default_na=False).set_index("image_path")
    assert set(trufor.index) == set(scores.index), "TruFor and the hybrid were scored on different images"
    scores["trufor"] = trufor["score"].reindex(scores.index)
    scores = scores.reset_index()
    for name, (column, per_template) in SYSTEMS.items():
        scores[f"{name} flag"] = scores[column] >= cross_fitted(scores, column, per_template)
    return scores


def summary(part: pd.DataFrame, name: str) -> dict:
    column, _ = SYSTEMS[name]
    forged, flagged = part["label"].to_numpy() == 1, part[f"{name} flag"].to_numpy()
    caught, rejected = int((forged & flagged).sum()), int((~forged & flagged).sum())
    return {"auroc": auroc(part["label"], part[column]), "caught": caught, "n_forged": int(forged.sum()),
            "false_alarms": rejected, "n_genuine": int((~forged).sum()), "recall": caught / forged.sum(),
            "bpcer": rejected / (~forged).sum(), "precision": caught / max(caught + rejected, 1),
            "f1": 2 * caught / (caught + rejected + forged.sum())}


def main() -> None:
    results = {"pooled": {}, "device": {}, "difference": {}}
    frames = {seed: load(seed) for seed in SEEDS}
    for seed, frame in frames.items():
        for name in SYSTEMS:
            if seed == SEEDS[0] or name in ("Supervised", "Hybrid, m = 9"):
                results["pooled"][f"{name} (seed {seed})"] = summary(frame, name)
    first = frames[SEEDS[0]]
    for device, part in first.groupby("device"):
        results["device"][device] = {name: summary(part, name) for name in SYSTEMS}

    members = [np.where(first["card_id"] == card)[0] for card in first["card_id"].unique()]
    rng, draws = np.random.default_rng(42), []
    for _ in range(1000):
        sample = first.iloc[np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])]
        draws.append({name: summary(sample, name) for name in SYSTEMS})
    for name in SYSTEMS:
        entry = results["pooled"][f"{name} (seed {SEEDS[0]})"]
        for key in ("auroc", "recall", "bpcer", "precision"):
            entry[f"{key}_ci"] = np.percentile([d[name][key] for d in draws], [2.5, 97.5]).round(4).tolist()
        for key in ("auroc", "recall", "bpcer"):
            change = [d["Hybrid, m = 9"][key] - d[name][key] for d in draws]
            results["difference"][f"hybrid - {name}, {key}"] = np.percentile(change, [2.5, 97.5]).round(4).tolist()
    (BASE / "pooled_systems.json").write_text(json.dumps(results, indent=2))

    row = "| {} | {auroc:.3f} | {caught:,} / {n_forged:,} | {recall:.3f} | {false_alarms} / {n_genuine} | {bpcer:.3f} | {precision:.3f} | {f1:.3f} |"
    head = "| | AUROC | Caught | Recall | False alarms | BPCER | Precision | F1 |\n|" + " --- |" * 8
    print(head)
    for name, entry in results["pooled"].items():
        print(row.format(name, **entry))
    for device, entries in results["device"].items():
        print(f"\n{device}\n{head}")
        for name, entry in entries.items():
            print(row.format(name, **entry))
    print()
    for name in SYSTEMS:
        entry = results["pooled"][f"{name} (seed {SEEDS[0]})"]
        print(name, {k: v for k, v in entry.items() if k.endswith("_ci")})
    for key, value in results["difference"].items():
        print(key, value)


if __name__ == "__main__":
    main()
