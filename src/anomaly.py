"""Abnormal-basket detectors and their scoring against the known injected anomalies."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

SEED = 42
ANOMALY_FEATURES = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]


def zscore_flags(values, cutoff=3.0):
    z = (values - values.mean()) / values.std(ddof=0)
    return np.abs(z) > cutoff


def iqr_flags(values, k=1.5):
    q1, q3 = np.percentile(values, [25, 75])
    iqr = q3 - q1
    return (values < q1 - k * iqr) | (values > q3 + k * iqr)


def isolation_forest_flags(X, contamination):
    model = IsolationForest(contamination=contamination, random_state=SEED).fit(X)
    return model.predict(X) == -1


def score_flags(order_ids, flags, truth_ids):
    """Flagged count, true positives, precision, recall and F1 against the truth list."""
    flagged = set(np.asarray(order_ids)[np.asarray(flags)])
    truth = set(truth_ids)
    tp = len(flagged & truth)
    precision = tp / len(flagged) if flagged else 0.0
    recall = tp / len(truth) if truth else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"flagged": len(flagged), "true positives": tp, "precision": precision, "recall": recall, "F1": f1}


def impute_median(frame, columns):
    out = frame.copy()
    for col in columns:
        out[col] = out[col].fillna(out[col].median())
    return out
