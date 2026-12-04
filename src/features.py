"""Feature engineering and preprocessing shared by training and serving.

`build_features` is the first step of every saved pipeline (wrapped in a
FunctionTransformer), so the API transforms requests with exactly the same code that
produced the training matrix.
"""
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RESTAURANTS_PATH = "data/restaurants.csv"
SEED = 42

PEAK_HOURS = (19, 21)                      # inclusive
DISTANCE_BINS = [0, 2, 5, 10, np.inf]
DISTANCE_LABELS = ["0-2km", "2-5km", "5-10km", "10km+"]

NUMERIC_FEATURES = [
    "distance_km", "rider_load", "items", "order_value_inr", "promo_used",
    "avg_prep_min", "rating", "price_tier",
    "hour_sin", "hour_cos", "is_peak", "restaurant_freq", "distance_x_rain",
]
CATEGORICAL_FEATURES = ["city", "weather", "payment_mode", "cuisine", "distance_band"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Raw request fields the feature builder needs (the serving contract).
RAW_INPUT_COLUMNS = [
    "restaurant_id", "order_ts", "city", "items", "order_value_inr", "distance_km",
    "rider_load", "weather", "payment_mode", "promo_used",
]


@lru_cache(maxsize=1)
def _restaurants():
    return pd.read_csv(RESTAURANTS_PATH)[["restaurant_id", "cuisine", "rating", "avg_prep_min", "price_tier"]]


def restaurant_frequency(train):
    """Number of training orders per restaurant; computed once on the training set."""
    return {int(k): int(v) for k, v in train["restaurant_id"].value_counts().items()}


def build_features(df, freq_counts):
    """Turn raw order rows into the model feature frame.

    (a) joins restaurant attributes, (b) extracts hour and a 19-21h peak flag,
    (c) encodes hour cyclically, (d) frequency-encodes restaurant_id from the stored
    training counts (unknown id -> 0), (e) adds a distance x rain interaction and a
    distance band. Missing values are left for the pipeline's imputers.
    """
    out = df[RAW_INPUT_COLUMNS].copy()
    out["restaurant_id"] = out["restaurant_id"].astype(int)
    out = out.merge(_restaurants(), on="restaurant_id", how="left")

    ts = pd.to_datetime(out["order_ts"], format="ISO8601")
    hour = ts.dt.hour
    out["is_peak"] = hour.between(*PEAK_HOURS).astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    out["restaurant_freq"] = out["restaurant_id"].map(freq_counts).fillna(0).astype(float)

    rainy = out["weather"].isin(["rain", "heavy_rain"]).astype(float)
    out["distance_x_rain"] = out["distance_km"] * rainy
    band = pd.cut(out["distance_km"], bins=DISTANCE_BINS, labels=DISTANCE_LABELS, right=True)
    out["distance_band"] = band.astype(object).where(band.notna(), "unknown")

    out["weather"] = out["weather"].astype(object).where(out["weather"].notna(), np.nan)
    out[NUMERIC_FEATURES] = out[NUMERIC_FEATURES].astype(float)
    return out[FEATURES].set_index(df.index)


def make_preprocessor(linear, scale=True, extra_numeric=()):
    """Impute, scale numeric features and one-hot encode categoricals.

    Linear-family models drop the first level of each categorical so the design matrix
    with an intercept is full rank; tree models keep every level. `scale=False` keeps
    numeric features in their original units (useful for readable tree rules), and
    `extra_numeric` adds columns beyond the standard feature list.
    """
    steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scale", StandardScaler()))
    numeric = Pipeline(steps)
    onehot = OneHotEncoder(drop="first" if linear else None, handle_unknown="ignore", sparse_output=False)
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", onehot)])
    return ColumnTransformer([
        ("num", numeric, NUMERIC_FEATURES + list(extra_numeric)),
        ("cat", categorical, CATEGORICAL_FEATURES),
    ], verbose_feature_names_out=False)


def make_pipeline(estimator, freq_counts, linear, scale=True):
    """build_features -> preprocessing -> estimator, as one scikit-learn pipeline."""
    return Pipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("preprocess", make_preprocessor(linear, scale=scale)),
        ("model", estimator),
    ])


def eta_validation_split(train):
    """The single 80/20 validation split of the training set used throughout the ETA work."""
    return train_test_split(train, test_size=0.2, random_state=SEED)
