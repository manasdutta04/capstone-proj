"""Cleaning, validation, outlier flagging and imputation for the raw orders table.

The raw file is deliberately dirty (duplicates, two date formats, inconsistent city
names, values stored as text, impossible values and missing cells). Everything in this
module is deterministic so that the audit report can be regenerated exactly.
"""
import numpy as np
import pandas as pd

RAW_ORDERS_PATH = "data/orders.csv"

CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
WEATHER_VALUES = ["clear", "rain", "heavy_rain"]

# Columns whose missing cells are tracked through every cleaning step.
TRACKED_MISSING = ["distance_km", "prep_time_min", "rider_load", "weather"]
NUMERIC_IMPUTE = ["distance_km", "prep_time_min", "rider_load"]
CATEGORICAL_IMPUTE = ["weather"]

TS_MIN = pd.Timestamp("2026-01-01 00:00")
TS_MAX = pd.Timestamp("2026-04-30 23:59")


def load_raw_orders(path=RAW_ORDERS_PATH):
    """Load the raw orders, keeping the literal text "NA" in weather as text.

    With pandas defaults "NA" would already become missing at load time, which would
    hide the completeness defect that cleaning step 2 is meant to fix.
    """
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def count_missing(df):
    """Total missing cells across the tracked columns."""
    return int(df[TRACKED_MISSING].isna().sum().sum())


def _parse_order_ts(series):
    """Parse the two timestamp formats separately, each with an explicit format string."""
    text = series.astype(str).str.strip()
    year_first = text.str.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$")
    day_first = text.str.match(r"^\d{2}/\d{2}/\d{4} \d{2}:\d{2}$")
    unknown = ~(year_first | day_first)
    if unknown.any():
        raise ValueError(f"{int(unknown.sum())} order_ts values match neither known format")

    parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    parsed[year_first] = pd.to_datetime(text[year_first], format="%Y-%m-%d %H:%M")
    parsed[day_first] = pd.to_datetime(text[day_first], format="%d/%m/%Y %H:%M")
    return parsed


def _parse_order_value(series):
    """Convert values such as 'INR 1,240' (or plain numbers) to float."""
    cleaned = (series.astype(str)
               .str.replace("INR", "", regex=False)
               .str.replace(",", "", regex=False)
               .str.strip())
    return pd.to_numeric(cleaned, errors="raise").astype(float)


def clean_orders(df):
    """Apply the four cleaning steps in order.

    Returns the cleaned frame and a log: one dict per stage with the row count and the
    missing-cell count (distance_km, prep_time_min, rider_load, weather).
    Remaining missing values are left in place, and order_value_inr / items are not
    altered beyond type conversion, so extreme baskets stay intact.
    """
    log = [{"step": "raw file", "rows": len(df), "missing_cells": count_missing(df)}]

    # Step 1: exact duplicate rows, keep the first occurrence.
    out = df.drop_duplicates(keep="first").reset_index(drop=True)
    log.append({"step": "1. remove exact duplicates", "rows": len(out), "missing_cells": count_missing(out)})

    # Step 2: standardise strings.
    out = out.copy()
    for col in out.select_dtypes(include=["object", "string"]).columns:
        out[col] = out[col].str.strip()
    out["city"] = out["city"].str.title().replace({"Bangalore": "Bengaluru"})
    out["weather"] = out["weather"].replace({"NA": np.nan})
    log.append({"step": "2. standardise strings", "rows": len(out), "missing_cells": count_missing(out)})

    # Step 3: correct types.
    out["order_value_inr"] = _parse_order_value(out["order_value_inr"])
    out["order_ts"] = _parse_order_ts(out["order_ts"])
    log.append({"step": "3. correct types", "rows": len(out), "missing_cells": count_missing(out)})

    # Step 4: impossible values (missing distance is kept; only negative values are removed).
    impossible = (out["items"] == 0) | (out["distance_km"] < 0)
    out = out.loc[~impossible].reset_index(drop=True)
    log.append({"step": "4. remove impossible values", "rows": len(out), "missing_cells": count_missing(out)})

    return out, log


def validate_clean(df):
    """Hard checks on the cleaned table; any failure raises AssertionError."""
    assert not df.duplicated().any(), "duplicate rows remain"
    assert set(df["city"].unique()) == set(CITIES), f"unexpected cities: {sorted(df['city'].unique())}"
    assert (df["items"] >= 1).all(), "items below 1"
    dist = df["distance_km"].dropna()
    assert (dist > 0).all(), "non-positive distance_km"
    assert pd.api.types.is_datetime64_any_dtype(df["order_ts"]), "order_ts is not datetime"
    assert df["order_ts"].notna().all(), "unparsed order_ts"
    assert df["order_ts"].between(TS_MIN, TS_MAX).all(), "order_ts outside 2026-01-01..2026-04-30"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order_value_inr not numeric"
    assert df["order_value_inr"].notna().all(), "order_value_inr has missing values"
    weather = df["weather"].dropna()
    assert weather.isin(WEATHER_VALUES).all(), "unexpected weather values"


def flag_outliers(train, test, column="order_value_inr"):
    """Add is_value_outlier using IQR fences learned on the training set only.

    Flagged rows are kept; nothing is removed or capped.
    """
    q1, q3 = train[column].quantile([0.25, 0.75])
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr

    train, test = train.copy(), test.copy()
    for part in (train, test):
        part["is_value_outlier"] = (~part[column].between(low, high)).astype(int)
    fences = {"q1": float(q1), "q3": float(q3), "iqr": float(iqr), "low": float(low), "high": float(high)}
    return train, test, fences


def impute_train_test(train, test):
    """Median (numeric) and mode (weather) imputation, learned on the training set only."""
    fill = {col: float(train[col].median()) for col in NUMERIC_IMPUTE}
    fill.update({col: train[col].mode().iloc[0] for col in CATEGORICAL_IMPUTE})

    train_imp = train.fillna(value=fill)
    test_imp = test.fillna(value=fill)
    assert train_imp.isna().sum().sum() == 0, "training set still has missing values"
    assert test_imp.isna().sum().sum() == 0, "test set still has missing values"
    return train_imp, test_imp, fill
