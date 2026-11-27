"""Summarize the reruns on the equalized images (data/sidtd_q75x2).

- Supervised baselines: test AUROC per seed, then mean and standard deviation over seeds.
- Field-aware PatchCore: test AUROC.
- Group bootstrap of field-aware PatchCore minus each baseline seed (2,000 replicates).
Writes results/summary_equal.json and prints a Markdown table for docs/results.md.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.bootstrap import ROOT, TEST_TYPES, load_scores, paired_bootstrap

RESULTS = ROOT / "results"
FIELD_DIR = RESULTS / "field_patchcore" / "all_fields_eq"


def main() -> None:
    groups = pd.read_csv(ROOT / "splits" / "sidtd_grouped.csv").set_index("image_path")["group"]
    field_scores = FIELD_DIR / "test_scores.csv"
    field_metrics = json.loads((FIELD_DIR / "metrics.json").read_text())
    summary = {"field_aware_patchcore": {t: field_metrics["test"][t]["auroc"] for t in TEST_TYPES}, "baselines": {}}

    lines = ["| Model | Seeds | AUROC inpainting | AUROC Crop & Replace |", "| --- | --- | --- | --- |"]
    for forgeries, label in [("inpaint", "E2, inpainting only"), ("all", "E1, all forgeries")]:
        runs = sorted((RESULTS / "baseline").glob(f"{forgeries}_equal_s*/metrics.json"))
        if not runs:
            continue
        per_seed = {}
        for path in runs:
            m = json.loads(path.read_text())
            seed_dir = path.parent
            boot = {t: paired_bootstrap(load_scores(field_scores, t), load_scores(seed_dir / "test_scores.csv", t),
                                        groups, "group") for t in TEST_TYPES}
            per_seed[m["seed"]] = {
                "auroc": {t: m["test"][t]["auroc"] for t in TEST_TYPES},
                "field_minus_baseline": {t: {k: boot[t][k] for k in ("diff_a_minus_b", "ci_diff",
                                                                     "share_of_replicates_with_diff_le_0")}
                                         for t in TEST_TYPES},
            }
        stats = {t: (float(np.mean([s["auroc"][t] for s in per_seed.values()])),
                     float(np.std([s["auroc"][t] for s in per_seed.values()], ddof=1)) if len(per_seed) > 1 else 0.0)
                 for t in TEST_TYPES}
        summary["baselines"][forgeries] = {"per_seed": per_seed, "mean_std": stats}
        cells = [f"{stats[t][0]:.3f} ± {stats[t][1]:.3f}" for t in TEST_TYPES]
        lines.append(f"| Supervised {label} | {len(per_seed)} | {cells[0]} | {cells[1]} |")
    f = summary["field_aware_patchcore"]
    lines.append(f"| Field-aware PatchCore (no forgeries) | - | {f[TEST_TYPES[0]]:.3f} | {f[TEST_TYPES[1]]:.3f} |")

    lines += ["", "| Baseline | Seed | Test forgeries | Field-aware minus baseline | 95% CI (group) | Share ≤ 0 |",
              "| --- | --- | --- | --- | --- | --- |"]
    for forgeries, data in summary["baselines"].items():
        for seed, s in data["per_seed"].items():
            for t in TEST_TYPES:
                b = s["field_minus_baseline"][t]
                lines.append(f"| {forgeries} | {seed} | {t} | {b['diff_a_minus_b']:+.3f} | "
                             f"[{b['ci_diff'][0]:+.3f}, {b['ci_diff'][1]:+.3f}] | "
                             f"{b['share_of_replicates_with_diff_le_0']:.3f} |")

    (RESULTS / "summary_equal.json").write_text(json.dumps(summary, indent=2))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
