"""Patient-disjoint five-fold cross-validation for Diabetes 130.

Every encounter is tested once per seed. Within each outer fold, the remaining
patients are split 75/25 into training and validation sets, which keeps the
60/20/20 proportions of the original single-split design. Out-of-fold
predictions are pooled before auditing, as in the NHANES analysis. The original
single-split run is kept in experiments.diabetes_130_single_split.
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import platform
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from fairlearn.postprocessing import ThresholdOptimizer
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


from common.paths import PROJECT_ROOT, run_results_dir, raw_data_dir
from common.config import DEFAULT_SEEDS, MODEL_NAMES
from common.models import make_model as _shared_make_model

ROOT = PROJECT_ROOT
DATA = raw_data_dir("diabetes_130") / "diabetic_data.csv"
OUT = run_results_dir("diabetes_130")
LOG = OUT / "logs/harmonized.log"
SEEDS = DEFAULT_SEEDS
MODELS = MODEL_NAMES
MIN_TRAIN_SUPPORT = 100
MIN_EO_VALIDATION_SUPPORT = 20
MIN_TEST_SUPPORT = 100
MIN_SENSITIVITY_SUPPORT = 20
TARGET_AXES = ["gender", "race", "age", "race_x_gender", "race_x_gender_x_age"]
AUDIT_AXES = ["race", "gender", "age", "race_x_gender", "race_x_age", "gender_x_age", "race_x_gender_x_age"]
SENSITIVE = ["race_audit", "gender_audit", "age_audit"]
DROP_FEATURES = {"encounter_id", "patient_nbr", "readmitted", "weight", "race", "gender", "age"}
EO_LOW = "__LOW_SUPPORT_POOLED__"


def setup_logger():
    OUT.mkdir(parents=True, exist_ok=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(LOG, mode="a"), logging.StreamHandler()], force=True)
    return logging.getLogger("diabetes130_harmonized")


def load_data():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pd.errors.DtypeWarning)
        d = pd.read_csv(DATA, na_values=["?"], low_memory=False)
    d = d[d.readmitted.isin(["<30", ">30", "NO"])].copy().reset_index(drop=True)
    d["y"] = (d.readmitted == "<30").astype("int8")
    d["race_audit"] = d.race.fillna("Missing/Unknown").astype(str)
    d["gender_audit"] = d.gender.fillna("Missing/Unknown").replace({"Unknown/Invalid": "Missing/Unknown"}).astype(str)
    d["age_audit"] = d.age.fillna("Missing/Unknown").astype(str)
    d["race_x_gender"] = d.race_audit + " × " + d.gender_audit
    d["race_x_age"] = d.race_audit + " × " + d.age_audit
    d["gender_x_age"] = d.gender_audit + " × " + d.age_audit
    d["race_x_gender_x_age"] = d.race_audit + " × " + d.gender_audit + " × " + d.age_audit
    xcols = [c for c in d.columns if c not in DROP_FEATURES and c not in SENSITIVE and
             c not in {"y", "race_x_gender", "race_x_age", "gender_x_age", "race_x_gender_x_age"}]
    X = d[xcols].copy()
    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col]):
            X[col] = X[col].astype("object")
    return d, X, xcols


def grouped_split(y, patient, seed):
    y = np.asarray(y, dtype=int)
    patient = np.asarray(patient)
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    train_val, test = next(outer.split(np.zeros(len(y)), y, patient))
    inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed + 1000)
    train_local, val_local = next(inner.split(np.zeros(len(train_val)), y[train_val], patient[train_val]))
    train, val = train_val[train_local], train_val[val_local]
    return train, val, test


N_FOLDS = 5
DESIGN = "patient_grouped_5fold_cv_pooled_out_of_fold"


def cv_folds(y, patient, seed):
    """Yield (fold, train, validation, test) for patient-disjoint five-fold CV.

    Fold 1 reproduces the original single split for the same seed.
    """
    y = np.asarray(y, dtype=int)
    patient = np.asarray(patient)
    outer = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    for fold, (train_val, test) in enumerate(outer.split(np.zeros(len(y)), y, patient), start=1):
        inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed + 1000 + fold - 1)
        train_local, val_local = next(inner.split(np.zeros(len(train_val)), y[train_val], patient[train_val]))
        yield fold, train_val[train_local], train_val[val_local], test


def make_transformer(X_train):
    categorical = [c for c in X_train.columns if not pd.api.types.is_numeric_dtype(X_train[c])]
    numeric = [c for c in X_train.columns if c not in categorical]
    num_pipe = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                         ("scale", StandardScaler())])
    cat_pipe = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                         ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=50))])
    return ColumnTransformer([("numeric", num_pipe, numeric), ("categorical", cat_pipe, categorical)],
                             sparse_threshold=0.3)


def make_model(name, seed):
    return _shared_make_model(name, seed)


def support_map(a_train, y_train, cutoff):
    frame = pd.DataFrame({"a": np.asarray(a_train, dtype=str), "y": np.asarray(y_train, dtype=int)})
    counts = frame.groupby("a", observed=True).y.agg(n="size", positive_n="sum")
    counts["negative_n"] = counts.n - counts.positive_n
    active = set(counts.index[(counts.positive_n >= cutoff) & (counts.negative_n >= cutoff)])
    def collapse(values):
        values = np.asarray(values, dtype=str)
        return np.where(np.isin(values, list(active)), values, EO_LOW)
    return active, collapse, counts


def make_axis_values(d, axis):
    mapping = {
        "race": "race_audit", "gender": "gender_audit", "age": "age_audit",
        "race_x_gender": "race_x_gender", "race_x_age": "race_x_age",
        "gender_x_age": "gender_x_age", "race_x_gender_x_age": "race_x_gender_x_age",
    }
    return d[mapping[axis]].astype(str).to_numpy()


def reweigh_weights(a, y):
    a, y = np.asarray(a, dtype=str), np.asarray(y, dtype=int)
    df = pd.DataFrame({"a": a, "y": y})
    n = len(df)
    pa = df.a.value_counts() / n
    py = df.y.value_counts() / n
    pay = df.groupby(["a", "y"], observed=True).size() / n
    w = np.asarray([pa.loc[g] * py.loc[k] / pay.loc[(g, k)] for g, k in zip(a, y)], dtype=float)
    return w / w.mean(), w


def youden_threshold(y, scores):
    fpr, tpr, thresholds = roc_curve(y, scores)
    return float(thresholds[np.argmax(tpr - fpr)])


def expected_metrics(y, positive_probability, score):
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(positive_probability, dtype=float), 0, 1)
    score = np.asarray(score, dtype=float)
    pos, neg = y == 1, y == 0
    tp, fp = float(p[pos].sum()), float(p[neg].sum())
    fn, tn = float((1-p[pos]).sum()), float((1-p[neg]).sum())
    pred_pos = tp + fp
    tpr, fpr = tp / pos.sum() if pos.any() else np.nan, fp / neg.sum() if neg.any() else np.nan
    mcc_den = np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
    return {
        "n": len(y), "positive_n": int(pos.sum()), "negative_n": int(neg.sum()),
        "accuracy": (tp+tn)/len(y), "balanced_accuracy": (tpr + 1-fpr)/2,
        "tpr": tpr, "fpr": fpr, "specificity": 1-fpr,
        "ppv": tp/pred_pos if pred_pos else np.nan, "selection_rate": pred_pos/len(y),
        "f1": 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else np.nan,
        "mcc": (tp*tn-fp*fn)/mcc_den if mcc_den else np.nan,
        "roc_auc": roc_auc_score(y, score), "average_precision": average_precision_score(y, score),
    }


def is_substantive(g):
    return "Missing" not in str(g) and "Unknown" not in str(g) and EO_LOW not in str(g)


def record_condition(y, pred_p, score, d_test, base, performance, group_rows):
    metrics = expected_metrics(y, pred_p, score)
    performance.append({**base, **metrics})
    for axis in AUDIT_AXES:
        a = make_axis_values(d_test, axis)
        for g in sorted(np.unique(a)):
            idx = a == g
            yp, pp = y[idx], pred_p[idx]
            pos, neg = yp == 1, yp == 0
            pos_n, neg_n = int(pos.sum()), int(neg.sum())
            tp = float(pp[pos].sum()) if pos_n else np.nan
            fp = float(pp[neg].sum()) if neg_n else np.nan
            pos_pred = tp + fp if np.isfinite(tp) and np.isfinite(fp) else np.nan
            group_rows.append({
                **base, "audit_axis": axis, "group": g, "n": int(idx.sum()),
                "positive_n": pos_n, "negative_n": neg_n,
                "adequate_support": pos_n >= MIN_TEST_SUPPORT and neg_n >= MIN_TEST_SUPPORT,
                "substantive_group": is_substantive(g),
                "tpr": tp/pos_n if pos_n else np.nan, "fpr": fp/neg_n if neg_n else np.nan,
                "selection_rate": float(pp.sum()/idx.sum()),
                "ppv": tp/pos_pred if pos_pred and pos_pred > 0 else np.nan,
            })


def save_checkpoint(seed, model, tables):
    folder = OUT / "checkpoints" / f"seed_{seed}_{model}"
    folder.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(folder / f"{name}.csv", index=False)
    (folder / "DONE").write_text("complete\n", encoding="utf-8")


def checkpoint_table(name):
    paths = sorted((OUT / "checkpoints").glob(f"seed_*_*/{name}.csv"))
    frames = [pd.read_csv(p) for p in paths if p.stat().st_size > 1]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fit_fold_eo(model, Xva, yva, Xte, dva, dte, axis, active, baseline_pred):
    """Fit Fairlearn EO on validation data and return expected test decisions."""
    raw_va = make_axis_values(dva, axis)
    val_counts = pd.DataFrame({"a": raw_va, "y": yva}).groupby("a", observed=True).y.agg(n="size", positive_n="sum")
    val_counts["negative_n"] = val_counts.n - val_counts.positive_n
    eo_active = {g for g in active if g in val_counts.index and
                 val_counts.loc[g, "positive_n"] >= MIN_EO_VALIDATION_SUPPORT and
                 val_counts.loc[g, "negative_n"] >= MIN_EO_VALIDATION_SUPPORT}

    def eo_collapse(values):
        values = np.asarray(values, dtype=str)
        return np.where(np.isin(values, list(eo_active)), values, EO_LOW)

    eo_va, eo_te = eo_collapse(raw_va), eo_collapse(make_axis_values(dte, axis))
    pooled_counts = pd.Series(yva[eo_va == EO_LOW]).value_counts()
    pool_is_estimable = (pooled_counts.get(0, 0) >= MIN_EO_VALIDATION_SUPPORT and
                         pooled_counts.get(1, 0) >= MIN_EO_VALIDATION_SUPPORT)
    fit_mask = np.isin(eo_va, list(eo_active)) | ((eo_va == EO_LOW) & pool_is_estimable)
    policy_groups = eo_va[fit_mask]
    test_policy_mask = np.isin(eo_te, np.unique(policy_groups))
    info = {"eo_groups": len(set(eo_va)), "eo_training_supported_groups": len(active),
            "eo_groups_with_validation_support": len(eo_active),
            "eo_validation_low_support_n": int((eo_va == EO_LOW).sum()),
            "pooled_low_support_estimable": bool(pool_is_estimable)}
    if len(set(policy_groups)) < 2 or len(np.unique(yva[fit_mask])) < 2:
        return baseline_pred.astype(float), {**info, "status": "not_estimable_baseline_fallback",
                                             "test_global_baseline_fallback_n": len(baseline_pred)}
    post = ThresholdOptimizer(estimator=model, constraints="equalized_odds",
                              objective="balanced_accuracy_score", prefit=True,
                              predict_method="predict_proba")
    Xva_dense = Xva.toarray() if hasattr(Xva, "toarray") else Xva
    Xte_dense = Xte.toarray() if hasattr(Xte, "toarray") else Xte
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        post.fit(Xva_dense[fit_mask], yva[fit_mask], sensitive_features=policy_groups)
        eo_pred = baseline_pred.astype(float)
        eo_pred[test_policy_mask] = post.interpolated_thresholder_._pmf_predict(
            Xte_dense[test_policy_mask], sensitive_features=eo_te[test_policy_mask])[:, 1]
    return eo_pred, {**info, "status": "estimated",
                     "test_global_baseline_fallback_n": int((~test_policy_mask).sum())}


def run_seed(seed, models, d, X, y, patient, log):
    """Run all folds for one seed and save one checkpoint per classifier."""
    n = len(y)
    conditions = [("baseline", "none")] + [(method, axis) for axis in TARGET_AXES
                                           for method in ("reweighing", "equalized_odds_postprocessing")]
    pred = {m: {c: np.full(n, np.nan) for c in conditions} for m in models}
    score = {m: {c: np.full(n, np.nan) for c in conditions} for m in models}
    tables = {m: {"performance": [], "groups": [], "support": [], "fold": []} for m in models}
    for fold, tr, va, te in cv_folds(y, patient, seed):
        p_tr, p_va, p_te = patient[tr], patient[va], patient[te]
        if (set(p_tr) & set(p_va)) or (set(p_tr) & set(p_te)) or (set(p_va) & set(p_te)):
            raise RuntimeError("Patient overlap across train, validation, and test")
        transform = make_transformer(X.iloc[tr])
        Xtr, Xva, Xte = transform.fit_transform(X.iloc[tr]), transform.transform(X.iloc[va]), transform.transform(X.iloc[te])
        ytr, yva = y[tr], y[va]
        dtr, dva, dte = d.iloc[tr], d.iloc[va], d.iloc[te]
        log.info("seed=%d fold=%d train/val/test=%d/%d/%d transformed=%s", seed, fold, len(tr), len(va), len(te), Xtr.shape)
        for model_name in models:
            model = make_model(model_name, seed)
            with warnings.catch_warnings(record=True) as ws:
                warnings.simplefilter("always", ConvergenceWarning)
                model.fit(Xtr, ytr)
            for w in ws:
                if issubclass(w.category, ConvergenceWarning):
                    log.warning("seed=%d fold=%d %s convergence warning: %s", seed, fold, model_name, w.message)
            score_va, score_te = model.predict_proba(Xva)[:, 1], model.predict_proba(Xte)[:, 1]
            baseline_pred = (score_te >= youden_threshold(yva, score_va)).astype(float)
            pred[model_name][("baseline", "none")][te] = baseline_pred
            score[model_name][("baseline", "none")][te] = score_te
            for axis in TARGET_AXES:
                a_train = make_axis_values(dtr, axis)
                active, collapse, train_counts = support_map(a_train, ytr, MIN_TRAIN_SUPPORT)
                a_tr = collapse(a_train)
                rw, raw_factors = reweigh_weights(a_tr, ytr)
                support = tables[model_name]["support"]
                support.append({"seed": seed, "fold": fold, "model": model_name, "target_axis": axis,
                                "supported_train_groups": len(active),
                                "pooled_train_encounters": int((a_tr == EO_LOW).sum()),
                                "reweigh_factor_max": float(raw_factors.max()),
                                "reweigh_factor_min": float(raw_factors.min()),
                                "combined_weight_max": float(rw.max()),
                                "combined_weight_min": float(rw.min())})
                for group, row in train_counts.iterrows():
                    support.append({"seed": seed, "fold": fold, "model": model_name, "target_axis": axis,
                                    "support_group": group, "train_n": int(row.n),
                                    "train_positive_n": int(row.positive_n),
                                    "train_negative_n": int(row.negative_n),
                                    "used_as_mitigation_group": group in active})
                rw_model = make_model(model_name, seed)
                rw_model.fit(Xtr, ytr, sample_weight=rw)
                rw_va, rw_te = rw_model.predict_proba(Xva)[:, 1], rw_model.predict_proba(Xte)[:, 1]
                pred[model_name][("reweighing", axis)][te] = (rw_te >= youden_threshold(yva, rw_va)).astype(float)
                score[model_name][("reweighing", axis)][te] = rw_te
                eo_pred, info = fit_fold_eo(model, Xva, yva, Xte, dva, dte, axis, active, baseline_pred)
                pred[model_name][("equalized_odds_postprocessing", axis)][te] = eo_pred
                score[model_name][("equalized_odds_postprocessing", axis)][te] = score_te
                tables[model_name]["fold"].append({"seed": seed, "fold": fold, "model": model_name,
                                                   "target_axis": axis, **info})
                if info["status"] != "estimated":
                    log.warning("seed=%d fold=%d model=%s target=%s EO not estimable; baseline fallback",
                                seed, fold, model_name, axis)
                del rw_model, rw_va, rw_te
                gc.collect()
            log.info("seed=%d fold=%d model=%s completed", seed, fold, model_name)
            del model, score_va, score_te
            gc.collect()
        del Xtr, Xva, Xte, transform
        gc.collect()
    for model_name in models:
        for method, axis in conditions:
            p, s = pred[model_name][(method, axis)], score[model_name][(method, axis)]
            if np.isnan(p).any() or np.isnan(s).any():
                raise RuntimeError(f"Missing out-of-fold predictions for seed={seed} {model_name} {method} {axis}")
            record_condition(y, p, s, d, {"seed": seed, "model": model_name, "method": method,
                                          "target_axis": axis, "validation_design": DESIGN},
                             tables[model_name]["performance"], tables[model_name]["groups"])
        save_checkpoint(seed, model_name, tables[model_name])
        log.info("seed=%d model=%s checkpoint saved: %d pooled conditions", seed, model_name,
                 len(tables[model_name]["performance"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--restart", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true",
                        help="Rebuild the combined files from existing checkpoints without fitting models")
    args = parser.parse_args()
    seeds = [args.seed] if args.seed else SEEDS
    models = [args.model] if args.model else MODELS
    log = setup_logger()
    start = time.time()
    if args.restart and (OUT / "checkpoints").exists():
        import shutil
        shutil.rmtree(OUT / "checkpoints")
    (OUT / "checkpoints").mkdir(parents=True, exist_ok=True)
    log.info("Loading UCI Diabetes 130, binary early-readmission task (five-fold CV)")
    d, X, feature_cols = load_data()
    y = d.y.to_numpy(dtype=int)
    patient = d.patient_nbr.to_numpy()
    log.info("eligible encounters=%d, patients=%d, prevalence=%.4f, features=%d",
             len(d), pd.Series(patient).nunique(), y.mean(), len(feature_cols))

    if not args.aggregate_only:
        for seed in seeds:
            todo = [m for m in models if not (OUT / "checkpoints" / f"seed_{seed}_{m}" / "DONE").exists()]
            if not todo:
                log.info("seed=%d requested model checkpoints exist; skipping", seed)
                continue
            run_seed(seed, todo, d, X, y, patient, log)

    performance = checkpoint_table("performance")
    groups = checkpoint_table("groups")
    support = checkpoint_table("support")
    fold = checkpoint_table("fold")
    performance.to_csv(OUT / "performance_by_split.csv", index=False)
    groups.to_csv(OUT / "group_metrics_by_split.csv", index=False)
    support.to_csv(OUT / "mitigation_support_by_split.csv", index=False)
    fold.to_csv(OUT / "eo_calibration_support.csv", index=False)
    import xgboost
    environment = {"python": platform.python_version(), "platform": platform.platform(),
                   "numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
                   "fairlearn": "0.15.0", "scipy": scipy.__version__, "xgboost_version": xgboost.__version__,
                   "validation_design": DESIGN, "outer_folds": N_FOLDS,
                   "seeds_configured": SEEDS, "models_configured": MODELS, "target_axes": TARGET_AXES,
                   "audit_axes": AUDIT_AXES, "n_eligible_encounters": len(d), "n_features": len(feature_cols)}
    (OUT / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
    splits = []
    for seed in SEEDS:
        for fold_id, tr, va, te in cv_folds(y, patient, seed):
            splits.append({"seed": seed, "fold": fold_id, "train_n": len(tr), "validation_n": len(va),
                           "test_n": len(te), "positive_test": int(y[te].sum()),
                           "patient_overlap_n": int(len(set(patient[tr]) & set(patient[va])) +
                                                    len(set(patient[tr]) & set(patient[te])) +
                                                    len(set(patient[va]) & set(patient[te])))})
    (OUT / "split_manifest.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")
    log.info("Five-fold CV aggregation complete in %.1f minutes; pooled conditions=%d",
             (time.time()-start)/60, len(performance))


if __name__ == "__main__":
    main()
