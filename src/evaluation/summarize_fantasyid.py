"""Compare field-aware PatchCore and the supervised baseline on FantasyID, per attack type.

For each attack: genuine captures of the templates that attack occurs in, plus that attack.
AUROC on the out-of-fold scores of all folds, mean and standard deviation of the per-fold AUROC,
and a paired bootstrap of the difference (field-aware minus supervised) that resamples cards
(the three captures of a card and all its manipulations move together).
Writes results/fantasyid/summary_<jpeg>_<train-attacks>_s<seed>.json and prints Markdown tables.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from src.data.fantasyid_protocol import ATTACK_GROUPS
from src.evaluation.bootstrap import ROOT, paired_bootstrap
from src.evaluation.metrics import auroc


def attack_subset(scores: pd.DataFrame, attack: str) -> pd.DataFrame:
    forged = scores[scores["attack"] == attack]
    genuine = scores[(scores["label"] == 0) & scores["template"].isin(forged["template"].unique())]
    return pd.concat([genuine, forged])


def per_fold(subset: pd.DataFrame) -> tuple[float, float]:
    values = [auroc(g["label"], g["score"]) for _, g in subset.groupby("eval_fold") if g["label"].nunique() == 2]
    return float(np.mean(values)), float(np.std(values, ddof=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jpeg", default="equal")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-attacks", choices=["transplanted", "original"], default="transplanted")
    args = parser.parse_args()

    base = ROOT / "results" / "fantasyid"
    field = pd.read_csv(base / "field_patchcore" / args.jpeg / "test_scores.csv", keep_default_na=False)
    supervised = pd.read_csv(base / "baseline" / f"{args.jpeg}_{args.train_attacks}_s{args.seed}" / "test_scores.csv")
    groups = field.set_index("image_path")["card_id"]

    summary, rows = {}, []
    for attack, category in ATTACK_GROUPS.items():
        a, b = attack_subset(field, attack), attack_subset(supervised, attack)
        if a.empty:
            continue
        boot = paired_bootstrap(a.set_index("image_path")[["label", "score"]],
                                b.set_index("image_path")[["label", "score"]], groups, "group")
        summary[attack] = {"category": category, "field_aware": per_fold(a), "supervised": per_fold(b), **boot}
        rows.append(f"| {attack} | {category} | {boot['auroc_a']:.3f} [{boot['ci_a'][0]:.3f}, {boot['ci_a'][1]:.3f}] "
                    f"| {boot['auroc_b']:.3f} [{boot['ci_b'][0]:.3f}, {boot['ci_b'][1]:.3f}] "
                    f"| {boot['diff_a_minus_b']:+.3f} [{boot['ci_diff'][0]:+.3f}, {boot['ci_diff'][1]:+.3f}] "
                    f"| {boot['share_of_replicates_with_diff_le_0']:.3f} | {boot['n_genuine']} / {boot['n_forged']} |")

    (base / f"summary_{args.jpeg}_{args.train_attacks}_s{args.seed}.json").write_text(json.dumps(summary, indent=2))
    print("| Attack | FantasyID category | Field-aware PatchCore AUROC [95% CI] | Supervised AUROC [95% CI] "
          "| Difference [95% CI] | Share ≤ 0 | Genuine / forged |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    print("\n".join(rows))
    print("\nPer-fold AUROC, mean ± std (field-aware / supervised):")
    for attack, s in summary.items():
        print(f"- {attack}: {s['field_aware'][0]:.3f} ± {s['field_aware'][1]:.3f} / "
              f"{s['supervised'][0]:.3f} ± {s['supervised'][1]:.3f}")


if __name__ == "__main__":
    main()
