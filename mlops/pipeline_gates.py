"""Release gates: data quality, model quality and output sanity.

Run from the repository root:
    PYTHONPATH=. python -m mlops.pipeline_gates                   # gates the committed training data
    PYTHONPATH=. python -m mlops.pipeline_gates --train other.csv # gates another training file

Each gate returns pass/fail with reasons. The process exits with status 1 if any gate fails.
"""
import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, root_mean_squared_error

from src.features import build_features

# The minority share is configurable: 5 percent is the default floor, and it is relaxed
# for a naturally rare event rather than forcing an artificial balance.
DEFAULT_MIN_MINORITY_SHARE = 0.05
ETA_MAX_RMSE_RATIO = 0.70          # final RMSE must be at least 30% below the baseline
PR_AUC_MIN_LIFT = 2.0              # cancel-risk PR-AUC must be at least twice the positive rate


def _result(name, reasons, details):
    return {"gate": name, "passed": not reasons, "reasons": reasons, "details": details}


def data_quality_gate(train, eta, cancel, min_minority_share):
    reasons = []
    prep = cancel[:2]                                        # build_features -> preprocess
    X = np.asarray(prep.transform(train), dtype=float)
    expected = cancel.named_steps["model"].n_features_in_
    if np.isnan(X).any():
        reasons.append(f"{int(np.isnan(X).sum())} missing values remain after the pipeline's imputation")
    if X.shape[1] != expected:
        reasons.append(f"feature count {X.shape[1]} differs from the expected {expected}")
    values = set(train["cancelled"].dropna().unique())
    if not values <= {0, 1} or len(values) != 2:
        reasons.append(f"target 'cancelled' is not binary 0/1 (values {sorted(values)})")
    features = build_features(train, eta.steps[0][1].kw_args["freq_counts"])
    constant = [c for c in features.columns if features[c].nunique(dropna=True) <= 1]
    if constant:
        reasons.append(f"constant feature(s): {', '.join(constant)}")
    minority = float(train["cancelled"].value_counts(normalize=True).min())
    if minority < min_minority_share:
        reasons.append(f"minority-class share {minority:.4f} is below {min_minority_share:.4f}")
    return _result("data quality", reasons, {"rows": len(train), "features_after_pipeline": X.shape[1],
                                             "expected_features": int(expected), "minority_share": round(minority, 4),
                                             "min_minority_share": min_minority_share})


def model_gate(train, test, eta, cancel):
    reasons = []
    baseline = root_mean_squared_error(test["delivery_time_min"],
                                       np.full(len(test), train["delivery_time_min"].mean()))
    model_rmse = root_mean_squared_error(test["delivery_time_min"], eta.predict(test))
    if model_rmse > ETA_MAX_RMSE_RATIO * baseline:
        reasons.append(f"ETA RMSE {model_rmse:.3f} is not 30% below the baseline {baseline:.3f}")
    proba = cancel.predict_proba(test)[:, 1]
    if np.isnan(proba).any():
        reasons.append("cancel-risk probabilities contain NaN")
    positive_rate = float(test["cancelled"].mean())
    pr_auc = float(average_precision_score(test["cancelled"], np.nan_to_num(proba)))
    if pr_auc < PR_AUC_MIN_LIFT * positive_rate:
        reasons.append(f"cancel-risk PR-AUC {pr_auc:.4f} is below twice the positive rate ({positive_rate:.4f})")
    return _result("model", reasons, {"eta_rmse": round(model_rmse, 3), "eta_baseline_rmse": round(baseline, 3),
                                      "cancel_pr_auc": round(pr_auc, 4), "positive_rate": round(positive_rate, 4)})


def output_gate(test, eta, cancel, threshold):
    reasons = []
    labels = (cancel.predict_proba(test)[:, 1] >= threshold).astype(int)
    if not set(np.unique(labels)) <= {0, 1}:
        reasons.append("cancel-risk labels are not all 0 or 1")
    eta_pred = eta.predict(test)
    if (eta_pred <= 0).any():
        reasons.append(f"{int((eta_pred <= 0).sum())} ETA predictions are not positive")
    return _result("output", reasons, {"label_values": sorted(int(v) for v in np.unique(labels)),
                                       "eta_min": round(float(eta_pred.min()), 3)})


def run_gates(train_path="data/train.csv", test_path="data/test.csv",
              min_minority_share=DEFAULT_MIN_MINORITY_SHARE):
    train, test = pd.read_csv(train_path), pd.read_csv(test_path)
    eta = joblib.load("models/eta_pipeline.joblib")
    cancel = joblib.load("models/cancel_pipeline.joblib")
    with open("models/cancel_threshold.json") as handle:
        threshold = json.load(handle)["threshold"]
    return [data_quality_gate(train, eta, cancel, min_minority_share),
            model_gate(train, test, eta, cancel),
            output_gate(test, eta, cancel, threshold)]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Release gates for the order-intelligence models")
    parser.add_argument("--train", default="data/train.csv")
    parser.add_argument("--test", default="data/test.csv")
    parser.add_argument("--min-minority-share", type=float, default=DEFAULT_MIN_MINORITY_SHARE)
    args = parser.parse_args(argv)
    results = run_gates(args.train, args.test, args.min_minority_share)
    for r in results:
        print(f"[{'PASS' if r['passed'] else 'FAIL'}] {r['gate']} gate: {json.dumps(r['details'])}")
        for reason in r["reasons"]:
            print(f"    reason: {reason}")
    failed = [r["gate"] for r in results if not r["passed"]]
    print("RELEASE BLOCKED: " + ", ".join(failed) + " gate failed" if failed else "ALL GATES PASSED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
