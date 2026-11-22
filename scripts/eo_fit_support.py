"""Support actually available when fitting intersection-targeted EO.

The equalized-odds rules depend only on the data partitions and the outcome,
not on the classifier, so this script rebuilds the training, validation and
test partitions of every fit (one split of Yale ED or BRFSS, or one fold of a
cross-validated task) and replays the grouping rules of each experiment for
the race-by-sex-by-age target. For each fit it reports

* how many groups received their own EO rule and the smallest numbers of
  positive and negative validation cases among them;
* the validation support of the pooled rule shared by small groups, if any;
* the share of test records that received their own group rule, the shared
  pooled rule, or the baseline decision (no estimable rule).

An evaluation is one seed: a single split for Yale ED and BRFSS, or the five
folds of a cross-validated task combined. The summary therefore reports the
largest share of baseline decisions both for a single fit and for a complete
evaluation.

Outputs (results/supplement/):
  eo_fit_support_by_fit.csv        one row per fit
  eo_fit_support.csv               one row per task
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from common.config import DEFAULT_SEEDS
from common.fairness import LOW_VALIDATION_GROUP, calibration_groups, map_prediction_groups
from common.paths import RESULTS_ROOT, RUN_RESULTS_ROOT

POOLED = "__LOW_SUPPORT_POOLED__"
SHARED_LABELS = {POOLED, LOW_VALIDATION_GROUP}


def summarize_evaluation(own: list[str], val_groups: np.ndarray, y_val: np.ndarray,
                         test_rule: np.ndarray, shared_label: str | None) -> dict:
    """Summarize one evaluation.

    own          groups with their own EO rule
    val_groups   validation records mapped to the groups used in fitting
    test_rule    per test record: 'own', 'shared' or 'baseline'
    shared_label label of the pooled rule in val_groups, or None
    """
    val = pd.DataFrame({"g": val_groups, "y": y_val}).groupby("g").y.agg(pos="sum", n="size")
    val["neg"] = val.n - val.pos
    own_val = val.loc[[g for g in own if g in val.index]]
    shared = val.loc[shared_label] if shared_label is not None and shared_label in val.index else None
    shares = pd.Series(test_rule).value_counts(normalize=True)
    return {
        "source": "rebuilt partitions",
        "own_rule_groups": len(own),
        "min_validation_positive_own": int(own_val.pos.min()),
        "min_validation_negative_own": int(own_val.neg.min()),
        "shared_rule_validation_positive": int(shared.pos) if shared is not None else 0,
        "shared_rule_validation_negative": int(shared.neg) if shared is not None else 0,
        "test_share_own_rule": float(shares.get("own", 0.0)),
        "test_share_shared_rule": float(shares.get("shared", 0.0)),
        "test_share_baseline": float(shares.get("baseline", 0.0)),
        "test_records": len(test_rule),
    }


def calibrated_rule_types(a_val, y_val, a_test, min_per_class):
    """Replay calibration_groups/map_prediction_groups (BRFSS and NHANES)."""
    val_mapped, valid = calibration_groups(a_val, y_val, min_per_class)
    test_mapped = map_prediction_groups(a_test, valid)
    own = sorted(set(valid) - SHARED_LABELS)
    rule = np.where(np.isin(test_mapped, own), "own",
                    np.where(np.isin(test_mapped, list(valid)), "shared", "baseline"))
    # Records of a training-pooled group fitted as its own validation group
    # still share one rule across several original groups.
    shared_label = LOW_VALIDATION_GROUP if LOW_VALIDATION_GROUP in valid else (
        POOLED if POOLED in valid else None)
    if POOLED in valid and LOW_VALIDATION_GROUP in valid:
        val_mapped = np.where(val_mapped == POOLED, LOW_VALIDATION_GROUP, val_mapped)
    return own, val_mapped, rule, shared_label


def yale() -> list[dict]:
    import pyreadr
    from experiments import yale_ed as m

    d = pyreadr.read_r(str(m.RAW))["df"]
    _, y, sens, site, _, _ = m.prepare_data(d)
    y = np.asarray(y, dtype=int)
    axis = "race_x_gender_x_age_band"
    rows = []
    for seed in DEFAULT_SEEDS:
        tr, va, te = m.stratified_three_way(y, np.asarray(site), seed)
        _, (_, supported, collapse) = m.group_map_for_fit(sens[axis].iloc[tr], y[tr])
        a_val, a_test = collapse(sens[axis].iloc[va]), collapse(sens[axis].iloc[te])
        tab = pd.crosstab(a_val, y[va]).reindex(columns=[0, 1], fill_value=0)
        valid = set(tab.index[(tab[0] > 0) & (tab[1] > 0)])
        own = sorted(valid - {POOLED})
        rule = np.where(np.isin(a_test, own), "own",
                        np.where(np.isin(a_test, list(valid)), "shared", "baseline"))
        row = summarize_evaluation(own, a_val, y[va], rule, POOLED if POOLED in valid else None)
        rows.append({"dataset": "yale", "seed": seed, "fold": 0,
                     "train_min": m.MIN_CELL_SUPPORT, "validation_min": 1, **row})
    return rows


def brfss() -> list[dict]:
    """BRFSS from stored logs when the raw XPT file is not available.

    The training support of every group is logged by the experiment, and the
    test counts come from the baseline group metrics. Validation counts are not
    logged, so they are left empty; groups with their own training rule are
    counted as having their own EO rule, since the validation minimum is one
    case of each class.
    """
    from experiments import brfss_2023 as m

    if m.RAW.exists():
        d = m.read_compact_data(logging.getLogger("eo_fit_support"))
        y = d.y.to_numpy(int)
        axis = "race_x_sex_x_age"
        values = d[axis].astype(str).to_numpy()
        rows = []
        for seed in DEFAULT_SEEDS:
            tr, va, te = m.split_indices(y, d._STATE.to_numpy(), seed)
            _, collapse, _ = m.group_fit_map(values[tr], y[tr])
            own, val_mapped, rule, shared = calibrated_rule_types(
                collapse(values[va]), y[va], collapse(values[te]), m.CAL_MIN_CLASS)
            rows.append({"dataset": "brfss", "seed": seed, "fold": 0,
                         "train_min": m.MIN_CELL_SUPPORT, "validation_min": m.CAL_MIN_CLASS,
                         "source": "rebuilt partitions",
                         **summarize_evaluation(own, val_mapped, y[va], rule, shared)})
        return rows

    run = RUN_RESULTS_ROOT / "brfss_2023"
    support = pd.read_csv(run / "mitigation_training_support.csv")
    support = support[support.target_axis.eq("race_x_sex_x_age")]
    groups = pd.read_csv(run / "group_metrics_by_split.csv")
    groups = groups[groups.method.eq("baseline") & groups.audit_axis.eq("race_x_sex_x_age")]
    rows = []
    for seed in DEFAULT_SEEDS:
        sup = support[support.seed.eq(seed)].drop_duplicates("group")
        own = sup[sup.used_as_group.astype(bool)]
        test = groups[groups.seed.eq(seed)].drop_duplicates("group").set_index("group").n
        own_n = test.reindex(own.group).fillna(0).sum()
        rows.append({"dataset": "brfss", "seed": seed, "fold": 0,
                     "train_min": m.MIN_CELL_SUPPORT, "validation_min": m.CAL_MIN_CLASS,
                     "source": "stored logs (validation counts not logged)",
                     "own_rule_groups": len(own),
                     "min_validation_positive_own": np.nan,
                     "min_validation_negative_own": np.nan,
                     "min_training_positive_own": int(own.train_positive_n.min()),
                     "min_training_negative_own": int(own.train_negative_n.min()),
                     "shared_rule_validation_positive": np.nan,
                     "shared_rule_validation_negative": np.nan,
                     "test_share_own_rule": float(own_n / test.sum()),
                     "test_share_shared_rule": float(1 - own_n / test.sum()),
                     "test_share_baseline": 0.0,
                     "test_records": int(test.sum())})
    return rows


def diabetes() -> list[dict]:
    from experiments import diabetes_130 as m

    d, _, _ = m.load_data()
    y = d.y.to_numpy(int)
    patient = d.patient_nbr.to_numpy()
    axis = "race_x_gender_x_age"
    values = m.make_axis_values(d, axis)
    rows = []
    for seed in DEFAULT_SEEDS:
        for fold, tr, va, te in m.cv_folds(y, patient, seed):
            active, _, _ = m.support_map(values[tr], y[tr], m.MIN_TRAIN_SUPPORT)
            val = pd.DataFrame({"a": values[va], "y": y[va]}).groupby("a").y.agg(pos="sum", n="size")
            val["neg"] = val.n - val.pos
            eo_active = sorted(g for g in active if g in val.index and
                               val.loc[g, "pos"] >= m.MIN_EO_VALIDATION_SUPPORT and
                               val.loc[g, "neg"] >= m.MIN_EO_VALIDATION_SUPPORT)
            val_mapped = np.where(np.isin(values[va], eo_active), values[va], POOLED)
            pooled_y = y[va][val_mapped == POOLED]
            pool_ok = (pooled_y.sum() >= m.MIN_EO_VALIDATION_SUPPORT and
                       (1 - pooled_y).sum() >= m.MIN_EO_VALIDATION_SUPPORT)
            in_own = np.isin(values[te], eo_active)
            rule = np.where(in_own, "own", "shared" if pool_ok else "baseline")
            rows.append({"dataset": "diabetes130", "seed": seed, "fold": fold,
                         "train_min": m.MIN_TRAIN_SUPPORT,
                         "validation_min": m.MIN_EO_VALIDATION_SUPPORT,
                         **summarize_evaluation(eo_active, val_mapped, y[va], rule,
                                                POOLED if pool_ok else None)})
    return rows


def nhanes() -> list[dict]:
    from experiments import nhanes as m

    d = pd.read_csv(m.DATA)
    axis = "sex_x_race_ethnicity_x_age_group"
    names = {"hba1c_high": "nhanes_hba1c", "measured_bp_high": "nhanes_bp",
             "obesity_bmi30": "nhanes_obesity"}
    rows = []
    for task in m.TASKS:
        eligible = d[d.adult_domain.eq(1) & d[task].notna()].reset_index(drop=True)
        y = eligible[task].astype(int).to_numpy()
        values = eligible[axis].astype(str).to_numpy()
        for seed in DEFAULT_SEEDS:
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
            for fold, (dev, te) in enumerate(cv.split(np.zeros(len(y)), y), start=1):
                tr, va = train_test_split(dev, test_size=0.25, random_state=seed + fold * 101,
                                          stratify=y[dev])
                _, collapse, _, _ = m.train_group_map(values[tr], y[tr])
                own, val_mapped, rule, shared = calibrated_rule_types(
                    collapse(values[va]), y[va], collapse(values[te]), m.CAL_MIN_CLASS)
                rows.append({"dataset": names[task], "seed": seed, "fold": fold,
                             "train_min": m.TRAIN_MIN_CLASS, "validation_min": m.CAL_MIN_CLASS,
                             **summarize_evaluation(own, val_mapped, y[va], rule, shared)})
    return rows


def summarize(by_fit: pd.DataFrame) -> pd.DataFrame:
    baseline_records = by_fit.test_share_baseline * by_fit.test_records
    per_evaluation = (baseline_records.groupby([by_fit.dataset, by_fit.seed]).sum()
                      / by_fit.groupby(["dataset", "seed"]).test_records.sum())
    evaluation_max = per_evaluation.groupby(level="dataset").max().rename(
        "test_share_baseline_max_evaluation")
    return (by_fit.groupby("dataset", sort=False)
            .agg(train_min=("train_min", "first"), validation_min=("validation_min", "first"),
                 evaluations=("seed", "nunique"), fits=("seed", "size"),
                 own_rule_groups_min=("own_rule_groups", "min"),
                 own_rule_groups_max=("own_rule_groups", "max"),
                 min_validation_positive_own=("min_validation_positive_own", "min"),
                 min_validation_negative_own=("min_validation_negative_own", "min"),
                 source=("source", "first"),
                 test_share_own_rule=("test_share_own_rule", "mean"),
                 test_share_shared_rule=("test_share_shared_rule", "mean"),
                 test_share_shared_rule_max_fit=("test_share_shared_rule", "max"),
                 test_share_baseline=("test_share_baseline", "mean"),
                 test_share_baseline_max_fit=("test_share_baseline", "max"))
            .join(evaluation_max)
            .reset_index())


def main(output_dir: Path | None = None) -> None:
    output_dir = Path(output_dir) if output_dir is not None else RESULTS_ROOT / "supplement"
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = yale() + brfss() + diabetes() + nhanes()
    by_fit = pd.DataFrame(rows)
    by_fit.to_csv(output_dir / "eo_fit_support_by_fit.csv", index=False)
    summary = summarize(by_fit)
    summary.to_csv(output_dir / "eo_fit_support.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30,
                           "display.float_format", "{:.3f}".format):
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
