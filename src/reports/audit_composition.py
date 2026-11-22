"""Composition of the main intersectional audits and a same-records comparison.

For every task, seed and classifier, the supported race-by-sex-by-age groups of
the baseline audit (primary support minimum) define a fixed set of test
records. On those records the script reports

* coverage: share of the test records that belong to a supported group;
* which race, sex and age categories remain among the supported groups and
  which recorded categories are absent;
* the AOD by sex, race/ethnicity and age recomputed on the same records, next
  to the intersectional AOD, so that both audits compare the same people.

Marginal rates are obtained by summing the group-level true-positive and
false-positive counts (rate x class size, rounded) within each category.

Outputs (results/supplement/):
  audit_composition_by_run.csv   one row per task, seed and classifier
  audit_composition.csv          one row per task (means over the runs)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from common.paths import RESULTS_ROOT, RUN_RESULTS_ROOT
from reports.paper_inputs import (
    SPECS,
    _is_substantive,
    _rate_column,
    _supported_rows,
    _task_name,
    _task_slice,
    load_dataset_outputs,
)

RACE_AXES = {"race", "race_ethnicity"}
AGE_AXES = {"age", "age_band", "age_group"}
SEX_AXES = {"gender", "sex"}


def split_label(name: str, label: str) -> tuple[str, str, str]:
    """Return (race, sex, age) for an intersectional group label."""
    if name == "nhanes":
        sex, race, age = [part.strip() for part in label.split("|")]
    else:
        race, sex, age = [part.strip() for part in label.split("×")]
    return race, sex, age


def _range_aod(tpr: np.ndarray, fpr: np.ndarray) -> float:
    return float(0.5 * ((tpr.max() - tpr.min()) + (fpr.max() - fpr.min())))


def _marginal_aod(cells: pd.DataFrame, key: str) -> float:
    agg = cells.groupby(key)[["tp", "fp", "positive_n", "negative_n"]].sum()
    if len(agg) < 2:
        return float("nan")
    return _range_aod((agg.tp / agg.positive_n).to_numpy(), (agg.fp / agg.negative_n).to_numpy())


def recorded_categories(groups: pd.DataFrame, axes: set[str]) -> list[str]:
    rows = groups[groups.audit_axis.isin(axes)]
    rows = rows[_is_substantive(rows)]
    return sorted(rows.group.astype(str).unique())


def build(test_records: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, spec in SPECS.items():
        _, groups = load_dataset_outputs(RUN_RESULTS_ROOT, name)
        groups = groups[groups.method.eq("baseline")]
        tasks = sorted(groups.task.dropna().unique()) if name == "nhanes" else [None]
        for source_task in tasks:
            task_groups = _task_slice(groups, name, source_task)
            dataset = _task_name(name, source_task)
            all_race = recorded_categories(task_groups, RACE_AXES)
            all_age = recorded_categories(task_groups, AGE_AXES)
            main = task_groups[task_groups.audit_axis.eq(spec["main_axis"])]
            supported = _supported_rows(main, spec["primary_support"], substantive_only=True)
            for (seed, model), cell in supported.groupby(["seed", "model"], sort=False):
                cell = cell.copy()
                tpr = cell[_rate_column(cell, "tpr", spec)].to_numpy(float)
                fpr = cell[_rate_column(cell, "fpr", spec)].to_numpy(float)
                cell["tp"] = np.rint(tpr * cell.positive_n)
                cell["fp"] = np.rint(fpr * cell.negative_n)
                parts = cell.group.astype(str).map(lambda g: split_label(name, g))
                cell["race"] = parts.str[0]
                cell["sex"] = parts.str[1]
                cell["age"] = parts.str[2]
                total = test_records.loc[(dataset, int(seed), model)]
                races = sorted(cell.race.unique())
                ages = sorted(cell.age.unique())
                rows.append({
                    "dataset": dataset, "seed": int(seed), "model": model,
                    "minimum": spec["primary_support"],
                    "groups": len(cell),
                    "records_in_supported_groups": int(cell.n.sum()),
                    "test_records": int(total),
                    "coverage": float(cell.n.sum() / total),
                    "race_categories_audited": len(races),
                    "race_categories_recorded": len(all_race),
                    "race_audited": "; ".join(races),
                    "race_absent": "; ".join(c for c in all_race if c not in races),
                    "age_categories_audited": len(ages),
                    "age_categories_recorded": len(all_age),
                    "age_audited": "; ".join(ages),
                    "age_absent": "; ".join(c for c in all_age if c not in ages),
                    "sex_categories_audited": cell.sex.nunique(),
                    "aod_sex_same_records": _marginal_aod(cell, "sex"),
                    "aod_race_same_records": _marginal_aod(cell, "race"),
                    "aod_age_same_records": _marginal_aod(cell, "age"),
                    "aod_intersection": _range_aod(tpr, fpr),
                })
    return pd.DataFrame(rows)


def summarize(by_run: pd.DataFrame) -> pd.DataFrame:
    text = ["race_audited", "race_absent", "age_audited", "age_absent"]
    numeric = ["groups", "coverage", "race_categories_audited", "race_categories_recorded",
               "age_categories_audited", "age_categories_recorded", "sex_categories_audited",
               "aod_sex_same_records", "aod_race_same_records", "aod_age_same_records",
               "aod_intersection"]
    out = by_run.groupby(["dataset", "minimum"], sort=False)[numeric].mean()
    for column in text:
        out[column] = by_run.groupby(["dataset", "minimum"], sort=False)[column].agg(
            lambda values: " / ".join(sorted(set(values))))
    out["runs"] = by_run.groupby(["dataset", "minimum"], sort=False).size()
    return out.reset_index()


def main(output_dir: Path | None = None) -> None:
    output_dir = Path(output_dir) if output_dir is not None else RESULTS_ROOT / "supplement"
    output_dir.mkdir(parents=True, exist_ok=True)
    perf = pd.read_csv(RUN_RESULTS_ROOT / "paper_inputs" / "performance_by_run.csv")
    test_records = (perf[perf.method.eq("Baseline")]
                    .set_index(["dataset", "seed", "model"]).test_records)
    by_run = build(test_records)
    by_run.to_csv(output_dir / "audit_composition_by_run.csv", index=False)
    summary = summarize(by_run)
    summary.to_csv(output_dir / "audit_composition.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30,
                           "display.float_format", "{:.3f}".format):
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
