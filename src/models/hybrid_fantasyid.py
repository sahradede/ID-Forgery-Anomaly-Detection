"""Hybrid of the supervised baseline and field-aware PatchCore on FantasyID (design in docs/decisions.md).

Nothing is trained and no attack is used to build the hybrid. For test fold k and supervised seed s:
- supervised: z_s = (logit - mean) / sd, with mean and sd of the logits of the genuine captures of its
  validation fold v = (k + 1) % 5 (all templates);
- field-aware, per template: z_f = (score - mean) / sd, with mean and sd of the leave-one-card-out
  training scores of that template's fold-k model;
- hybrid score h = max(z_s, z_f): a document is suspicious when either model finds it unusual
  for a genuine document;
- hybrid threshold: BPCER 5% of h on the genuine captures of fold v (supervised validation logits and
  the field-aware leave-one-card-out scores of the same images). Single-model thresholds for comparison:
  supervised at BPCER 5% of its validation logits, field-aware its own training threshold.
Reports per attack type, for each seed: AUROC of the three scores, APCER and BPCER at the thresholds,
and paired card-bootstrap differences of the hybrid against each single model.
Writes results/fantasyid/hybrid/{scores_s<seed>.csv, metrics.json}.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.fantasyid_protocol import ATTACK_GROUPS, N_FOLDS
from src.evaluation.bootstrap import paired_bootstrap
from src.evaluation.metrics import auroc

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results" / "fantasyid"


def standardize(values, reference) -> np.ndarray:
    reference = np.asarray(reference, dtype=float)
    return (np.asarray(values, dtype=float) - reference.mean()) / (reference.std() + 1e-8)


def hybrid_scores(seed: int, field_dir: Path) -> pd.DataFrame:
    field_test = pd.concat([pd.read_csv(p, keep_default_na=False)
                            for p in sorted((field_dir / "per_template").glob("*.csv")) if "_train" not in p.name])
    field_train = pd.concat([pd.read_csv(p) for p in sorted((field_dir / "per_template").glob("*_train.csv"))])
    parts = []
    for fold in range(N_FOLDS):
        fold_dir = BASE / "baseline" / f"equal_transplanted_s{seed}" / f"fold{fold}"
        val = pd.read_csv(fold_dir / "val_genuine_logits.csv")
        test = pd.read_csv(fold_dir / "test_logits.csv", keep_default_na=False)
        test["z_supervised"] = standardize(test["logit"], val["logit"])
        val["z_supervised"] = standardize(val["logit"], val["logit"])
        test["supervised_threshold"] = float(np.quantile(val["logit"], 0.95))

        field = field_test[field_test["eval_fold"] == fold].set_index("image_path")
        test = test.join(field[["score", "threshold", "top_field", "altered_fields"]], on="image_path")
        assert test["score"].notna().all(), "test image without a field-aware score"
        val_z = []
        for template, rows in test.groupby("template"):
            loo = field_train[(field_train["template"] == template) & (field_train["model_fold"] == fold)]
            test.loc[rows.index, "z_field"] = standardize(rows["score"], loo["score"])
            loo_val = loo[loo["image_path"].isin(val["image_path"])]
            val_z.append(pd.Series(standardize(loo_val["score"], loo["score"]), index=loo_val["image_path"].to_numpy()))
        val_z = pd.concat(val_z)
        val = val[val["image_path"].isin(val_z.index)]
        assert len(val) == len(val_z), "validation genuine images without a field-aware score"
        val_hybrid = np.maximum(val["z_supervised"].to_numpy(), val_z.loc[val["image_path"]].to_numpy())
        test["hybrid"] = np.maximum(test["z_supervised"], test["z_field"])
        test["hybrid_threshold"] = float(np.quantile(val_hybrid, 0.95))
        parts.append(test)
    return pd.concat(parts, ignore_index=True)


def evaluate(scores: pd.DataFrame) -> dict:
    groups = scores.set_index("image_path")["card_id"]
    models = {"field_aware": ("score", "threshold"), "supervised": ("logit", "supervised_threshold"),
              "hybrid": ("hybrid", "hybrid_threshold")}
    results = {}
    for attack, category in ATTACK_GROUPS.items():
        forged = scores[scores["attack"] == attack]
        genuine = scores[(scores["label"] == 0) & scores["template"].isin(forged["template"].unique())]
        subset = pd.concat([genuine, forged])
        entry = {"category": category, "n_genuine": len(genuine), "n_forged": len(forged)}
        for name, (column, threshold) in models.items():
            rejected = subset[column] >= subset[threshold]
            entry[name] = {"auroc": round(auroc(subset["label"], subset[column]), 3),
                           "apcer": round(float((~rejected[subset["label"] == 1]).mean()), 3),
                           "bpcer": round(float(rejected[subset["label"] == 0].mean()), 3)}
        hybrid = subset.set_index("image_path")[["label", "hybrid"]].rename(columns={"hybrid": "score"})
        for name, (column, _) in [("field_aware", models["field_aware"]), ("supervised", models["supervised"])]:
            other = subset.set_index("image_path")[["label", column]].rename(columns={column: "score"})
            boot = paired_bootstrap(hybrid, other, groups, "group")
            entry[f"hybrid_minus_{name}"] = {"diff": boot["diff_a_minus_b"], "ci": boot["ci_diff"]}
        results[attack] = entry
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--field-run", default="equal_loo", help="field-aware results folder with training scores")
    args = parser.parse_args()
    out = BASE / ("hybrid" if args.field_run == "equal_loo" else f"hybrid_{args.field_run}")
    out.mkdir(parents=True, exist_ok=True)
    rerun, earlier = BASE / "field_patchcore" / args.field_run / "test_scores.csv", BASE / "field_patchcore" / "equal" / "test_scores.csv"
    if args.field_run == "equal_loo" and rerun.exists() and earlier.exists():  # must reproduce the reported scores
        a = pd.read_csv(rerun).set_index("image_path")["score"]
        b = pd.read_csv(earlier).set_index("image_path")["score"]
        print(f"field-aware rerun vs earlier run: {len(a)} images, largest score difference "
              f"{(a - b.loc[a.index]).abs().max():.2e}")
    results = {}
    for seed in args.seeds:
        scores = hybrid_scores(seed, BASE / "field_patchcore" / args.field_run)
        scores.to_csv(out / f"scores_s{seed}.csv", index=False)
        results[seed] = evaluate(scores)
    (out / "metrics.json").write_text(json.dumps(results, indent=2))

    print("| Attack | Seed | AUROC field-aware / supervised / hybrid | APCER at BPCER 5%: field-aware / supervised / "
          "hybrid | BPCER hybrid | Hybrid − field-aware [95% CI] | Hybrid − supervised [95% CI] |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for seed, per_attack in results.items():
        for attack, e in per_attack.items():
            f, s, h = e["field_aware"], e["supervised"], e["hybrid"]
            d1, d2 = e["hybrid_minus_field_aware"], e["hybrid_minus_supervised"]
            print(f"| {attack} | {seed} | {f['auroc']:.3f} / {s['auroc']:.3f} / {h['auroc']:.3f} "
                  f"| {f['apcer']:.3f} / {s['apcer']:.3f} / {h['apcer']:.3f} | {h['bpcer']:.3f} "
                  f"| {d1['diff']:+.3f} [{d1['ci'][0]:+.3f}, {d1['ci'][1]:+.3f}] "
                  f"| {d2['diff']:+.3f} [{d2['ci'][0]:+.3f}, {d2['ci'][1]:+.3f}] |")


if __name__ == "__main__":
    main()
