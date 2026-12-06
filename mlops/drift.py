"""Input drift: two-sample Kolmogorov-Smirnov test and the Population Stability Index.

PSI bins are the reference set's deciles. For discrete columns several decile edges
coincide; duplicates are dropped and the number of bins actually used is reported.
Empty bins get a share of 1e-4 so the logarithm stays finite.
"""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

NUMERIC_INPUTS = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
NOT_MODEL_FEATURES = {"prep_time_min"}          # excluded by the leakage register, still monitored as an input
WEATHER_LEVELS = ["clear", "rain", "heavy_rain", "missing"]
EMPTY_SHARE = 1e-4
SEED = 42


def _psi(expected_share, actual_share):
    e = np.where(expected_share == 0, EMPTY_SHARE, expected_share)
    a = np.where(actual_share == 0, EMPTY_SHARE, actual_share)
    return float(np.sum((a - e) * np.log(a / e)))


def numeric_psi(reference, current, n_bins=10):
    ref = pd.Series(reference).dropna().to_numpy(dtype=float)
    cur = pd.Series(current).dropna().to_numpy(dtype=float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)))
    bins = len(edges) - 1
    if bins < 2:                                 # a single bin: both shares are 1, PSI is 0 by definition
        return 0.0, max(bins, 1)
    inner = edges[1:-1]                          # outer edges open, so values beyond the reference range still count
    ref_share = np.bincount(np.searchsorted(inner, ref, side="right"), minlength=bins) / len(ref)
    cur_share = np.bincount(np.searchsorted(inner, cur, side="right"), minlength=bins) / len(cur)
    return _psi(ref_share, cur_share), bins


def categorical_psi(reference, current, levels=WEATHER_LEVELS):
    ref = pd.Series(reference).fillna("missing").value_counts(normalize=True).reindex(levels, fill_value=0)
    cur = pd.Series(current).fillna("missing").value_counts(normalize=True).reindex(levels, fill_value=0)
    return _psi(ref.to_numpy(), cur.to_numpy()), ref, cur


def drift_status(psi):
    if psi < 0.1:
        return "no drift"
    return "monitor" if psi <= 0.2 else "significant drift"


def drift_table(reference, current):
    rows = []
    for col in NUMERIC_INPUTS:
        psi, bins = numeric_psi(reference[col], current[col])
        ks = ks_2samp(reference[col].dropna(), current[col].dropna())
        rows.append({"feature": col, "model feature?": "no (not a model feature)" if col in NOT_MODEL_FEATURES else "yes",
                     "bins used": bins, "KS statistic": float(ks.statistic), "KS p-value": float(ks.pvalue),
                     "PSI": psi, "status": drift_status(psi)})
    psi, _, _ = categorical_psi(reference["weather"], current["weather"])
    rows.append({"feature": "weather (clear / rain / heavy_rain / missing)", "model feature?": "yes",
                 "bins used": len(WEATHER_LEVELS), "KS statistic": np.nan, "KS p-value": np.nan,
                 "PSI": psi, "status": drift_status(psi)})
    return pd.DataFrame(rows)


def shifted_copy(test, distance_shift=4.0, heavy_rain_share=0.25, seed=SEED):
    """Distance + 4 km, and other weather rows (missing included) relabelled heavy_rain
    at random until heavy_rain is exactly 25 percent of rows (rounded to a whole row)."""
    shifted = test.copy()
    shifted["distance_km"] = shifted["distance_km"] + distance_shift
    target = int(round(heavy_rain_share * len(shifted)))
    current = int((shifted["weather"] == "heavy_rain").sum())
    candidates = shifted.index[shifted["weather"] != "heavy_rain"]          # includes missing weather
    rng = np.random.default_rng(seed)
    chosen = rng.choice(candidates, size=target - current, replace=False)
    shifted.loc[chosen, "weather"] = "heavy_rain"
    return shifted, {"before": current, "relabelled": target - current, "after": target, "rows": len(shifted)}
