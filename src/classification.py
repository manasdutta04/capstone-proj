"""Metrics, business cost and pipeline helpers for the cancellation-risk models."""
import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import FunctionTransformer

from src.features import build_features, make_preprocessor

SEED = 42
TARGET = "cancelled"

# Business costs in INR.
COST_FN = 120   # a cancellation we did not flag: a wasted rider dispatch
COST_FP = 15    # a flag on an order that would have completed: a proactive confirmation call
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)


OUTCOME_COLUMNS = ["refund_issued", "delivery_time_min"]


def build_features_with_outcomes(df, freq_counts):
    """The standard features plus two columns recorded after the outcome.

    Used only to demonstrate target leakage; never used by a served model.
    """
    out = build_features(df, freq_counts)
    for col in OUTCOME_COLUMNS:
        out[col] = df[col].astype(float).to_numpy()
    return out


def stratified_folds(n_splits=5):
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)


def make_classifier_pipeline(estimator, freq_counts, linear, sampler=None, scale=True):
    """build_features -> preprocessing -> [sampler] -> estimator.

    imblearn's Pipeline applies a sampler only while fitting, so oversampling happens on
    the training folds only; validation folds and the test set are never resampled.
    """
    steps = [
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("preprocess", make_preprocessor(linear, scale=scale)),
    ]
    if sampler is not None:
        steps.append(("sampler", sampler))
    steps.append(("model", estimator))
    return ImbPipeline(steps)


def cost_per_1000(y_true, y_pred):
    """Expected cost in INR per 1,000 orders."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    return (COST_FN * fn + COST_FP * fp) / len(y_true) * 1000


def cost_sweep(y_true, proba, thresholds=THRESHOLDS):
    """Cost per 1,000 orders for every threshold in the sweep."""
    rows = []
    for t in thresholds:
        pred = (proba >= t).astype(int)
        rows.append({"threshold": float(t), "cost_per_1000": cost_per_1000(y_true, pred),
                     "recall": recall_score(y_true, pred, zero_division=0),
                     "precision": precision_score(y_true, pred, zero_division=0),
                     "flagged_share": float(pred.mean())})
    return pd.DataFrame(rows)


def best_threshold(sweep):
    """Lowest-cost threshold; ties go to the lower threshold."""
    return float(sweep.sort_values(["cost_per_1000", "threshold"]).iloc[0]["threshold"])


def threshold_metrics(y_true, proba, threshold):
    pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "cost_per_1000": cost_per_1000(y_true, pred),
    }


def ranking_metrics(y_true, proba):
    return {"pr_auc": float(average_precision_score(y_true, proba)),
            "roc_auc": float(roc_auc_score(y_true, proba))}
