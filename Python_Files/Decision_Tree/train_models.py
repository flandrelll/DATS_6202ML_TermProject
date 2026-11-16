"""
LAYER 1 - Historical machine-learning models.

Run:  python train_models.py

What it does
  * reads the combined sample file and builds features known >= 24 h before departure
  * chronological 80/20 split on whole dates (every row of a date is in ONE partition)
  * date-based (expanding-window) cross-validation for tuning and model selection
  * compares a single decision tree, a random forest and histogram gradient boosting
  * handles the rare-cancellation problem with balanced class weights during training,
    then calibrates the probabilities so the app can show real percentages
  * evaluates with PR AUC, ROC AUC, Brier score, log loss and calibration plots
  * saves the production models, explanatory trees, metadata, metrics and risk thresholds
"""

from __future__ import annotations

import json
import os
import platform
import warnings
from datetime import datetime, timezone

import joblib
import matplotlib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor, RandomForestClassifier)
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss,
                             make_scorer, mean_absolute_error, mean_pinball_loss,
                             roc_auc_score)
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

import flight_common as fc

matplotlib.use("Agg")                       # write PNG files, no pop-up windows
import matplotlib.pyplot as plt             # noqa: E402

warnings.filterwarnings("ignore")

# ------------------------------- settings -------------------------------
TEST_SIZE = 0.20                 # latest 20% of dates are held out for the final test
N_CV_FOLDS = 4                   # expanding-window, date-based folds inside the training part
MAX_TRAIN_ROWS = 600_000         # evenly strided subsample cap (keeps date order) for big data
RANDOM_STATE = 42
FAST = os.environ.get("FLIGHT_FAST") == "1"   # quick smoke test: fewer trees and a tiny tuning grid
# Cancellation is rare, so train with balanced weights (then calibrate). Delay is not rare.
CLASS_WEIGHT = {"cancel": "balanced", "delay": None}
CALIBRATION = {"cancel": "sigmoid", "delay": "isotonic"}   # sigmoid is steadier with few positives
# Risk bands are RELATIVE to the historical base rate: Moderate >= m x base, High >= h x base
RISK_MULTIPLIERS = {"cancel": (1.5, 3.0), "delay": (1.25, 1.75)}
# -------------------------------------------------------------------------


# ============================== data and splits ==============================
def load_data() -> pd.DataFrame:
    path = fc.DATA_DIR / fc.INPUT_NAME
    if not path.exists():
        matches = sorted(fc.DATA_DIR.glob("*combined_sample*.csv"))
        if not matches:
            raise FileNotFoundError(f"No combined sample file found in {fc.DATA_DIR}")
        path = matches[0]
    print(f"Reading {path.name}")
    df = fc.add_features(pd.read_csv(path, low_memory=False))
    return df.sort_values("date", kind="stable").reset_index(drop=True)


def date_split(df: pd.DataFrame):
    """Chronological 80/20 split. The cutoff is a DATE, so a date is never split."""
    cutoff = df["date"].iloc[int(len(df) * (1 - TEST_SIZE))]
    return df["date"] < cutoff, cutoff


def date_folds(dates: pd.Series, n_splits: int = N_CV_FOLDS, first_frac: float = 0.4):
    """Expanding-window folds on whole dates: train on early dates, validate on the next block."""
    d = dates.values
    days = np.sort(np.unique(d))
    start = int(len(days) * first_frac)
    edges = np.linspace(start, len(days), n_splits + 1).astype(int)
    folds = []
    for k in range(n_splits):
        lo = days[edges[k]]
        hi = days[edges[k + 1]] if edges[k + 1] < len(days) else None
        tr = np.where(d < lo)[0]
        va = np.where((d >= lo) & ((d < hi) if hi is not None else True))[0]
        folds.append((tr, va))
    return folds


def stride_sample(frame: pd.DataFrame, cap: int) -> pd.DataFrame:
    if len(frame) <= cap:
        return frame
    keep = np.linspace(0, len(frame) - 1, cap).astype(int)
    return frame.iloc[keep]


# ================================ pipelines ================================
def onehot_pre():
    return ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), fc.CAT)],
        remainder="passthrough", verbose_feature_names_out=False)


def ordinal_pre():
    return ColumnTransformer(
        [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan),
          fc.CAT)], remainder="passthrough", verbose_feature_names_out=False)


CAT_MASK = [True] * len(fc.CAT) + [False] * len(fc.NUM)   # categorical columns come first


def candidates(cw):
    """(pipeline, parameter grid) for each of the three compared models."""
    n_trees = 40 if FAST else 200
    return {
        "Decision tree": (
            Pipeline([("pre", onehot_pre()),
                      ("model", DecisionTreeClassifier(class_weight=cw, random_state=RANDOM_STATE))]),
            {"model__max_depth": [3, 5] if FAST else [3, 4, 5, 6, 8],
             "model__min_samples_leaf": [100] if FAST else [50, 100, 200]}),
        "Random forest": (
            Pipeline([("pre", onehot_pre()),
                      ("model", RandomForestClassifier(
                          n_estimators=n_trees, max_features="sqrt", max_samples=0.5,
                          class_weight=("balanced_subsample" if cw else None),
                          n_jobs=-1, random_state=RANDOM_STATE))]),
            {"model__max_depth": [10] if FAST else [8, 14],
             "model__min_samples_leaf": [30] if FAST else [20, 60]}),
        "Gradient boosting": (
            Pipeline([("pre", ordinal_pre()),
                      ("model", HistGradientBoostingClassifier(
                          learning_rate=0.05, min_samples_leaf=100, l2_regularization=1.0,
                          categorical_features=CAT_MASK, class_weight=cw,
                          early_stopping=False, random_state=RANDOM_STATE))]),
            {"model__max_iter": [100] if FAST else [100, 250],
             "model__max_depth": [4] if FAST else [4, 6]}),
    }


# ================================= metrics =================================
def expected_calibration_error(y, p, bins=10):
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, len(edges) - 2)
    ece = 0.0
    for b in np.unique(idx):
        m = idx == b
        ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return ece


def clf_metrics(y, p, base):
    y = np.asarray(y)
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"PR_AUC": average_precision_score(y, p), "ROC_AUC": roc_auc_score(y, p),
            "Brier": brier_score_loss(y, p), "LogLoss": log_loss(y, p, labels=[0, 1]),
            "ECE": expected_calibration_error(y, p),
            "Brier_base_rate_only": brier_score_loss(y, np.full(len(y), base)),
            "LogLoss_base_rate_only": log_loss(y, np.full(len(y), base), labels=[0, 1])}


# ============================ classification task ============================
def run_task(df, is_train, mask, target, key, label, out):
    d = df[mask].reset_index(drop=True)
    tr_mask = is_train[mask].values
    tr_full, te = d[tr_mask], d[~tr_mask].reset_index(drop=True)
    tr = stride_sample(tr_full, MAX_TRAIN_ROWS).reset_index(drop=True)
    ytr, yte = tr[target].astype(int), te[target].astype(int)
    base = float(ytr.mean())
    print(f"\n==================== {label} ====================")
    print(f"train {len(tr):,} rows ({tr['date'].min().date()} to {tr['date'].max().date()}), "
          f"positive rate {base:.2%} | test {len(te):,} rows "
          f"({te['date'].min().date()} to {te['date'].max().date()}), rate {yte.mean():.2%}")

    folds = date_folds(tr["date"])
    cw = CLASS_WEIGHT[key]
    results, cv_rows, fitted = {}, [], {}

    for name, (pipe, grid) in candidates(cw).items():
        search = GridSearchCV(pipe, grid, cv=folds, n_jobs=1, refit=False,
                              scoring={"pr_auc": "average_precision", "roc_auc": "roc_auc"})
        search.fit(tr[fc.FEATURES], ytr)
        cvr = pd.DataFrame(search.cv_results_)
        best = cvr["mean_test_pr_auc"].idxmax()
        params = {k.replace("model__", ""): v for k, v in cvr.loc[best, "params"].items()}
        cv_rows.append({"model": name, "CV_PR_AUC": cvr.loc[best, "mean_test_pr_auc"],
                        "CV_PR_AUC_std": cvr.loc[best, "std_test_pr_auc"],
                        "CV_ROC_AUC": cvr.loc[best, "mean_test_roc_auc"], "best_params": params})
        # Probability calibration with the same date-based folds (each fold trains a clone and
        # calibrates on its later validation block; predictions are averaged)
        tuned = pipe.set_params(**cvr.loc[best, "params"])
        calibrated = CalibratedClassifierCV(tuned, method=CALIBRATION[key], cv=folds, ensemble=True)
        calibrated.fit(tr[fc.FEATURES], ytr)
        p = calibrated.predict_proba(te[fc.FEATURES])[:, 1]
        fitted[name] = calibrated
        results[name] = p
        print(f"  {name:<18} CV PR AUC {cvr.loc[best, 'mean_test_pr_auc']:.3f} "
              f"(+/-{cvr.loc[best, 'std_test_pr_auc']:.3f})  settings {params}")

    cv_df = pd.DataFrame(cv_rows).set_index("model")
    selected = cv_df["CV_PR_AUC"].idxmax()                  # chosen WITHOUT looking at the test set
    test_rows = {n: clf_metrics(yte, p, base) for n, p in results.items()}
    test_df = pd.DataFrame(test_rows).T
    print("\nTest-set results (calibrated probabilities):")
    print(test_df[["PR_AUC", "ROC_AUC", "Brier", "LogLoss", "ECE"]].round(4).to_string())
    print(f"No-skill reference: Brier {test_df['Brier_base_rate_only'].iloc[0]:.4f}, "
          f"log loss {test_df['LogLoss_base_rate_only'].iloc[0]:.4f}, PR AUC = base rate")
    print(f"Selected production model (best CV PR AUC): {selected}")

    # ---- calibration plot (all three models) ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for name, p in results.items():
        frac, mean = calibration_curve(yte, p, n_bins=10, strategy="quantile")
        axes[0].plot(mean, frac, marker="o", label=name)
    top = max(axes[0].get_xlim()[1], axes[0].get_ylim()[1])
    axes[0].plot([0, top], [0, top], "k--", lw=1, label="Perfect")
    axes[0].set(xlabel="Predicted probability", ylabel="Observed rate",
                title=f"{label}: calibration (test set)")
    axes[0].legend()
    axes[1].hist(results[selected], bins=40, color="#2a6f97")
    axes[1].set(xlabel="Predicted probability", ylabel="Flights",
                title=f"Predictions, {selected}")
    fig.tight_layout()
    fig.savefig(fc.ARTIFACT_DIR / f"calibration_{key}.png", dpi=130)
    plt.close(fig)

    # ---- explanatory tree: shallow, UNWEIGHTED, so leaf percentages are real historical rates ----
    expl = Pipeline([("pre", onehot_pre()),
                     ("model", DecisionTreeClassifier(max_depth=3, min_samples_leaf=200,
                                                      random_state=RANDOM_STATE))])
    expl.fit(tr[fc.FEATURES], ytr)
    names = expl.named_steps["pre"].get_feature_names_out()
    fig, ax = plt.subplots(figsize=(22, 8))
    plot_tree(expl.named_steps["model"], feature_names=names, class_names=["No", "Yes"],
              filled=True, proportion=True, fontsize=8, ax=ax)
    fig.savefig(fc.ARTIFACT_DIR / f"explain_tree_{key}.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    (fc.ARTIFACT_DIR / f"explain_tree_{key}_rules.txt").write_text(
        export_text(expl.named_steps["model"], feature_names=list(names)), encoding="utf-8")
    joblib.dump(expl, fc.ARTIFACT_DIR / f"explain_tree_{key}.joblib")

    # ---- risk thresholds (relative to the base rate) and how well they separate test flights ----
    mod, high = (m * base for m in RISK_MULTIPLIERS[key])
    p_sel = results[selected]
    bands = pd.cut(p_sel, [-np.inf, mod, high, np.inf], labels=["Low", "Moderate", "High"])
    band_table = (pd.DataFrame({"band": bands, "y": yte.values})
                  .groupby("band", observed=False)["y"].agg(flights="size", observed_rate="mean"))
    print("Risk bands on the test set:")
    print(band_table.round(4).to_string())

    for n, m in fitted.items():
        joblib.dump(m, fc.ARTIFACT_DIR / f"model_{key}_{n.lower().replace(' ', '_')}.joblib")
    joblib.dump(fitted[selected], fc.ARTIFACT_DIR / f"production_{key}.joblib")

    out["tasks"][key] = {
        "label": label, "selected_model": selected, "selection_rule": "highest mean date-fold CV PR AUC",
        "train_rows": int(len(tr)), "test_rows": int(len(te)),
        "train_positive_rate": base, "test_positive_rate": float(yte.mean()),
        "cv": cv_df.reset_index().to_dict(orient="records"),
        "test_metrics": {n: {k: float(v) for k, v in r.items()} for n, r in test_rows.items()},
        "risk_thresholds": {"moderate": float(mod), "high": float(high),
                            "rule": f"Moderate >= {RISK_MULTIPLIERS[key][0]}x and High >= "
                                    f"{RISK_MULTIPLIERS[key][1]}x the training base rate"},
        "risk_band_test_rates": {str(k): {"flights": int(v["flights"]),
                                          "observed_rate": None if pd.isna(v["observed_rate"])
                                          else float(v["observed_rate"])}
                                 for k, v in band_table.iterrows()},
        "class_weight_in_training": cw, "calibration": CALIBRATION[key],
    }
    return fitted


# ============================== delay minutes ==============================
def run_minutes(df, is_train, out):
    mask = df["ELIGIBLE_DELAY_REG"] == 1
    d = df[mask].reset_index(drop=True)
    tr_full, te = d[is_train[mask].values], d[~is_train[mask].values].reset_index(drop=True)
    tr = stride_sample(tr_full, MAX_TRAIN_ROWS).reset_index(drop=True)
    print(f"\n==================== Delay minutes (flights delayed >= 15 min) ====================")
    print(f"train {len(tr):,} | test {len(te):,}")
    folds = date_folds(tr["date"])
    y = te["ARR_DELAY"]
    metrics, models = {}, {}
    metrics["baseline_train_median_MAE"] = float(
        mean_absolute_error(y, np.full(len(y), tr["ARR_DELAY"].median())))
    for q, tag in ((0.5, "p50"), (0.8, "p80")):
        pipe = Pipeline([("pre", ordinal_pre()),
                         ("model", HistGradientBoostingRegressor(
                             loss="quantile", quantile=q, learning_rate=0.05,
                             min_samples_leaf=100, l2_regularization=1.0,
                             categorical_features=CAT_MASK, early_stopping=False,
                             random_state=RANDOM_STATE))])
        search = GridSearchCV(
            pipe, {"model__max_iter": [100] if FAST else [100, 250],
                   "model__max_depth": [3] if FAST else [3, 5]}, cv=folds,
            scoring=make_scorer(mean_pinball_loss, alpha=q, greater_is_better=False),
            n_jobs=1, refit=True)
        search.fit(tr[fc.FEATURES], tr["ARR_DELAY"])
        pred = search.predict(te[fc.FEATURES])
        models[tag] = search.best_estimator_
        metrics[tag] = {"pinball_loss": float(mean_pinball_loss(y, pred, alpha=q)),
                        "baseline_pinball_loss": float(mean_pinball_loss(
                            y, np.full(len(y), tr["ARR_DELAY"].quantile(q)), alpha=q)),
                        "coverage": float(np.mean(y <= pred)), "target_coverage": q,
                        "MAE": float(mean_absolute_error(y, pred)),
                        "cv_pinball_loss": float(-search.best_score_),
                        "best_params": {k.replace("model__", ""): v
                                        for k, v in search.best_params_.items()}}
        print(f"  {tag}: pinball {metrics[tag]['pinball_loss']:.2f} "
              f"(baseline {metrics[tag]['baseline_pinball_loss']:.2f}), "
              f"coverage {metrics[tag]['coverage']:.0%} (target {q:.0%}), MAE {metrics[tag]['MAE']:.1f} min")
    print(f"  baseline (always the training median) MAE: {metrics['baseline_train_median_MAE']:.1f} min")
    joblib.dump(models["p50"], fc.ARTIFACT_DIR / "production_minutes_p50.joblib")
    joblib.dump(models["p80"], fc.ARTIFACT_DIR / "production_minutes_p80.joblib")
    out["tasks"]["minutes"] = {"label": "Delay minutes if delayed >= 15 min",
                               "train_rows": int(len(tr)), "test_rows": int(len(te)),
                               "metrics": metrics}


# ================================== main ==================================
def main():
    fc.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()
    is_train, cutoff = date_split(df)
    print(f"{len(df):,} flights, {df['ORIGIN'].nunique()} origin airports | "
          f"train dates < {cutoff.date()} <= test dates")

    out = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__, "python_version": platform.python_version(),
        "source_file": fc.INPUT_NAME, "n_rows_total": int(len(df)),
        "train_date_range": [str(df.loc[is_train, "date"].min().date()),
                             str(df.loc[is_train, "date"].max().date())],
        "test_date_range": [str(df.loc[~is_train, "date"].min().date()),
                            str(df.loc[~is_train, "date"].max().date())],
        "split": f"chronological {int((1 - TEST_SIZE) * 100)}/{int(TEST_SIZE * 100)} on whole dates",
        "cv": f"{N_CV_FOLDS} expanding-window date-based folds inside the training part",
        "features": {"categorical": fc.CAT, "numeric": fc.NUM, "all": fc.FEATURES,
                     "excluded_outcome_columns": fc.LEAKY,
                     "weather_note": "forecast values issued about 48 hours before the valid hour "
                                     "(Open-Meteo previous_day2), so they are available 24 h before departure"},
        "categories": {c: sorted(df[c].dropna().unique().tolist()) for c in fc.CAT},
        "tasks": {},
    }
    run_task(df, is_train, df["ELIGIBLE_CANCEL"] == 1, "CANCELLED", "cancel",
             "Cancellation probability", out)
    run_task(df, is_train, df["ELIGIBLE_DELAY_CLASS"] == 1, "ARR_DEL15", "delay",
             "Arrival delay >= 15 min probability", out)
    run_minutes(df, is_train, out)

    (fc.ARTIFACT_DIR / "model_metadata.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    rows = []
    for key in ("cancel", "delay"):
        for n, m in out["tasks"][key]["test_metrics"].items():
            rows.append({"task": key, "model": n, **m,
                         "selected": n == out["tasks"][key]["selected_model"]})
    pd.DataFrame(rows).to_csv(fc.ARTIFACT_DIR / "validation_metrics.csv", index=False)
    print(f"\nSaved models, explanatory trees, calibration plots, metadata and metrics to:\n"
          f"  {fc.ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
