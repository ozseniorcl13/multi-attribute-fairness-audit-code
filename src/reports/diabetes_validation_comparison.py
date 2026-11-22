"""Compare the two Diabetes 130 validation designs from their per-seed outputs."""

import pandas as pd

from common.paths import RUN_RESULTS_ROOT, run_results_dir

DESIGNS = {
    "diabetes_130_single_split": "repeated_single_split_60_20_20",
    "diabetes_130": "five_fold_cv_combined_out_of_fold",
}
AXIS = "race_x_gender_x_age"
MINIMUM = 100


def _race(group: str) -> str:
    return str(group).split(" × ")[0]


def build_comparison() -> pd.DataFrame:
    rows = []
    for folder, design in DESIGNS.items():
        root = run_results_dir(folder)
        performance = pd.read_csv(root / "performance_by_split.csv")
        performance = performance[performance.method.eq("baseline") & performance.target_axis.eq("none")]
        groups = pd.read_csv(root / "group_metrics_by_split.csv")
        groups = groups[groups.method.eq("baseline") & groups.target_axis.eq("none") & groups.audit_axis.eq(AXIS)]
        if len(performance) != 9 or performance.duplicated(["seed", "model"]).any():
            raise ValueError(f"Expected 3 models × 3 seeds for {folder}")
        per_run = []
        for (seed, model), cell in groups.groupby(["seed", "model"]):
            supported = cell[(cell.positive_n >= MINIMUM) & (cell.negative_n >= MINIMUM)
                             & cell.substantive_group.astype(bool)]
            tpr, fpr = supported.tpr.to_numpy(float), supported.fpr.to_numpy(float)
            per_run.append({
                "groups": supported.group.nunique(),
                "race_categories": supported.group.map(_race).nunique(),
                "coverage": supported.n.sum() / cell.n.sum(),
                "aod": ((tpr.max() - tpr.min()) + (fpr.max() - fpr.min())) / 2 if len(tpr) >= 2 else float("nan"),
                "races": "; ".join(sorted(supported.group.map(_race).unique())),
            })
        per_run = pd.DataFrame(per_run)
        rows.append({
            "dataset": "Diabetes 130-US",
            "design": design,
            "mean_roc_auc": performance.roc_auc.mean(),
            "mean_balanced_accuracy": performance.balanced_accuracy.mean(),
            "mean_supported_three_way_groups_min100": per_run.groups.mean(),
            "min_supported_three_way_groups_min100": per_run.groups.min(),
            "max_supported_three_way_groups_min100": per_run.groups.max(),
            "mean_race_categories_supported": per_run.race_categories.mean(),
            "race_categories_supported": " | ".join(sorted(set(per_run.races))),
            "mean_record_coverage": per_run.coverage.mean(),
            "mean_three_way_aod_min100": per_run.aod.mean(),
        })
    return pd.DataFrame(rows)


def main() -> None:
    comparison = build_comparison()
    output = RUN_RESULTS_ROOT / "diabetes_validation_comparison.csv"
    comparison.to_csv(output, index=False)
    supplement = RUN_RESULTS_ROOT.parent / "supplement" / "diabetes_split_comparison.csv"
    supplement.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(supplement, index=False)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
