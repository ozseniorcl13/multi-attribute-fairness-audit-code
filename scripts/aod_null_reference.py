"""Null reference for the range-based AOD under no group disparity.

For each baseline audit (dataset, seed, classifier, audit axis, support
minimum), the observed AOD is compared with the AOD expected by chance when
every supported group shares the pooled TPR and FPR of the supported records.
Group sizes (positive and negative cases) are kept as observed, so the null
captures how much range is produced only by the number of groups and their
sizes.

Two null constructions are provided:

* binomial (all datasets): TP_g ~ Bin(n+_g, pooled TPR), FP_g ~ Bin(n-_g,
  pooled FPR), using the stored group-level counts;
* exact permutation (NHANES only, as a check): group labels are shuffled
  within each outcome class among the supported records, while predictions and
  outcomes stay fixed, using the stored out-of-fold predictions. Shuffling
  within class keeps every group's numbers of positive and negative cases
  exactly as observed, so the permutation answers the same question as the
  binomial null without its sampling assumption.

Outputs (results/supplement/):
  aod_null_by_run.csv        one row per audit
  aod_null_summary.csv       means across classifiers and evaluations
  aod_null_permutation_check.csv  NHANES binomial vs permutation
"""

from __future__ import annotations

import argparse
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from common.paths import RESULTS_ROOT, RUN_RESULTS_ROOT
from reports.paper_inputs import (
    SPECS,
    _rate_column,
    _supported_rows,
    _task_name,
    _task_slice,
    load_dataset_outputs,
)

SEED = 20261208


def _range_aod(tpr: np.ndarray, fpr: np.ndarray) -> np.ndarray:
    """AOD along the last axis: half the sum of the TPR and FPR ranges."""
    return 0.5 * ((tpr.max(-1) - tpr.min(-1)) + (fpr.max(-1) - fpr.min(-1)))


def binomial_null(n_pos, n_neg, tp, fp, draws: int, rng: np.random.Generator) -> np.ndarray:
    p = tp.sum() / n_pos.sum()
    q = fp.sum() / n_neg.sum()
    sim_tp = rng.binomial(n_pos, p, size=(draws, len(n_pos)))
    sim_fp = rng.binomial(n_neg, q, size=(draws, len(n_neg)))
    return _range_aod(sim_tp / n_pos, sim_fp / n_neg)


def audit_rng(*key) -> np.random.Generator:
    """Generator seeded by the audit identity, so each audit's draws are stable."""
    return np.random.default_rng([SEED, zlib.crc32("|".join(map(str, key)).encode())])


def build_null_table(draws: int) -> pd.DataFrame:
    rows = []
    for name, spec in SPECS.items():
        _, groups = load_dataset_outputs(RUN_RESULTS_ROOT, name)
        groups = groups[groups.method.eq("baseline")]
        tasks = sorted(groups.task.dropna().unique()) if name == "nhanes" else [None]
        for source_task in tasks:
            task_groups = _task_slice(groups, name, source_task)
            dataset = _task_name(name, source_task)
            for cutoff in spec["support_cutoffs"]:
                supported = _supported_rows(task_groups, cutoff, substantive_only=True)
                supported = supported[supported.audit_axis.isin(spec["audit_axes"])]
                for (seed, model, axis), cell in supported.groupby(["seed", "model", "audit_axis"], sort=False):
                    tpr = cell[_rate_column(cell, "tpr", spec)].to_numpy(float)
                    fpr = cell[_rate_column(cell, "fpr", spec)].to_numpy(float)
                    if len(tpr) < 2:
                        continue
                    n_pos = cell.positive_n.to_numpy(int)
                    n_neg = cell.negative_n.to_numpy(int)
                    tp = np.rint(tpr * n_pos)
                    fp = np.rint(fpr * n_neg)
                    observed = float(_range_aod(tpr, fpr))
                    null = binomial_null(n_pos, n_neg, tp, fp, draws,
                                          audit_rng(dataset, seed, model, axis, cutoff))
                    rows.append({
                        "dataset": dataset,
                        "seed": int(seed),
                        "model": model,
                        "axis": spec["audit_axes"][str(axis)],
                        "minimum": int(cutoff),
                        "primary": bool(cutoff == spec["primary_support"]),
                        "groups": len(tpr),
                        "min_positive_n": int(n_pos.min()),
                        "observed_aod": observed,
                        "null_mean": float(null.mean()),
                        "null_p95": float(np.quantile(null, 0.95)),
                        "excess_aod": observed - float(null.mean()),
                        "p_value": float((1 + (null >= observed).sum()) / (draws + 1)),
                    })
    return pd.DataFrame(rows)


def summarize(by_run: pd.DataFrame) -> pd.DataFrame:
    keys = ["dataset", "axis", "minimum", "primary"]
    summary = (by_run.groupby(keys)
               .agg(groups=("groups", "mean"),
                    observed_aod=("observed_aod", "mean"),
                    null_mean=("null_mean", "mean"),
                    null_p95=("null_p95", "mean"),
                    excess_aod=("excess_aod", "mean"),
                    max_p_value=("p_value", "max"),
                    audits=("observed_aod", "size"))
               .reset_index())
    summary["null_share_of_observed"] = summary.null_mean / summary.observed_aod
    return summary


def permute_within_class(codes: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Shuffle group codes separately among positive and negative records."""
    shuffled = codes.copy()
    for outcome in (0, 1):
        index = np.flatnonzero(y == outcome)
        shuffled[index] = rng.permutation(codes[index])
    return shuffled


def permutation_check(draws: int) -> pd.DataFrame:
    """Exact within-class label permutation on NHANES out-of-fold baseline predictions."""
    path = RUN_RESULTS_ROOT / "nhanes" / "oof_predictions_internal.csv.gz"
    columns = ["task", "seed", "model", "y", "sex", "race_ethnicity", "age_group",
               "sex_x_race_ethnicity_x_age_group", "method", "target_axis", "p_positive"]
    frame = pd.read_csv(path, usecols=columns)
    frame = frame[frame.method.eq("baseline")]
    axes = {"sex": "Sex/gender", "race_ethnicity": "Race/ethnicity",
            "age_group": "Age", "sex_x_race_ethnicity_x_age_group": "Intersection"}
    rows = []
    for (task, seed, model), cell in frame.groupby(["task", "seed", "model"], sort=False):
        y = cell.y.to_numpy(int)
        pred = cell.p_positive.to_numpy(float)
        for column, axis in axes.items():
            labels = cell[column].astype(str).to_numpy()
            pos_n = pd.Series(y).groupby(labels).sum()
            neg_n = pd.Series(1 - y).groupby(labels).sum()
            keep = pos_n.index[(pos_n >= 30) & (neg_n >= 30)]
            mask = np.isin(labels, keep)
            if len(keep) < 2:
                continue
            yy, pp, ll = y[mask], pred[mask], labels[mask]
            codes = pd.Categorical(ll, categories=keep).codes
            k = len(keep)

            def aod(c):
                tp = np.bincount(c, weights=pp * yy, minlength=k)
                npos = np.bincount(c, weights=yy, minlength=k)
                fp = np.bincount(c, weights=pp * (1 - yy), minlength=k)
                nneg = np.bincount(c, weights=1 - yy, minlength=k)
                return float(_range_aod(tp / npos, fp / nneg))

            observed = aod(codes)
            rng = audit_rng("permutation", task, seed, model, axis)
            null = np.array([aod(permute_within_class(codes, yy, rng)) for _ in range(draws)])
            rows.append({"task": task, "seed": int(seed), "model": model, "axis": axis,
                         "groups": k, "observed_aod": observed,
                         "perm_null_mean": float(null.mean()),
                         "perm_null_p95": float(np.quantile(null, 0.95))})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--perm-draws", type=int, default=500)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_ROOT / "supplement")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    by_run = build_null_table(args.draws)
    by_run.to_csv(args.output_dir / "aod_null_by_run.csv", index=False)
    summary = summarize(by_run)
    summary.to_csv(args.output_dir / "aod_null_summary.csv", index=False)

    check = permutation_check(args.perm_draws)
    check.to_csv(args.output_dir / "aod_null_permutation_check.csv", index=False)

    with pd.option_context("display.width", 200, "display.max_rows", 200,
                           "display.float_format", "{:.3f}".format):
        print(summary.drop(columns=["primary"]).to_string(index=False))
        print()
        print(check.groupby(["task", "axis"])[["groups", "observed_aod", "perm_null_mean", "perm_null_p95"]]
              .mean().to_string())


if __name__ == "__main__":
    main()
