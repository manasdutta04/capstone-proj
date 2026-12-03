"""Exploratory statistics and hypothesis tests on the training set.

Nothing in this module ever looks at the test set: every caller passes training data.
"""
import numpy as np
import pandas as pd
from scipy import stats

from src.cleaning import CITIES

WEATHERS = ["clear", "rain", "heavy_rain"]
ALPHA = 0.05


# ---------------------------------------------------------------- merging and group tables
def merge_reference_tables(train_imputed, restaurants, customers):
    """Left-join restaurants and customers onto the imputed training orders."""
    merged = train_imputed.merge(restaurants, on="restaurant_id", how="left", indicator="_merge_restaurant")
    merged = merged.merge(customers.drop(columns=["city"]), on="customer_id", how="left",
                          indicator="_merge_customer")
    assert (merged["_merge_restaurant"] != "left_only").all(), "orders with unknown restaurant_id"
    assert (merged["_merge_customer"] != "left_only").all(), "orders with unknown customer_id"
    assert len(merged) == len(train_imputed), "merge changed the row count"
    return merged


def city_weather_table(merged):
    """Mean delivery time, order count and cancellation rate by city and weather (pandas)."""
    return (merged.groupby(["city", "weather"])
            .agg(mean_delivery_min=("delivery_time_min", "mean"),
                 orders=("order_id", "count"),
                 cancel_rate=("cancelled", "mean"))
            .reindex(pd.MultiIndex.from_product([CITIES, WEATHERS], names=["city", "weather"])))


def late_share_by_city(merged, minutes=60):
    """Percentage of orders per city whose delivery took longer than `minutes` (pandas)."""
    return (merged.assign(late=merged["delivery_time_min"] > minutes)
            .groupby("city")["late"].mean().mul(100).reindex(CITIES))


def numpy_city_tables(delivery, city, weather, minutes=60):
    """The same two tables with Boolean masks and axis reductions, no row loops.

    Returns (late percentage per city, 5x3 matrix of mean delivery time city x weather).
    """
    city_mask = city[:, None] == np.array(CITIES)[None, :]            # (n, 5)
    weather_mask = weather[:, None] == np.array(WEATHERS)[None, :]    # (n, 3)
    late = (delivery > minutes)[:, None]                              # (n, 1)

    late_pct = (city_mask & late).sum(axis=0) / city_mask.sum(axis=0) * 100

    cell_mask = city_mask[:, :, None] & weather_mask[:, None, :]      # (n, 5, 3)
    totals = (cell_mask * delivery[:, None, None]).sum(axis=0)
    counts = cell_mask.sum(axis=0)
    mean_matrix = totals / counts
    return late_pct, mean_matrix


# ---------------------------------------------------------------- exploratory statistics
def skewness_table(train, columns=("delivery_time_min", "order_value_inr")):
    rows = []
    for col in columns:
        values = train[col].to_numpy(dtype=float)
        rows.append({"column": col,
                     "skew_raw": float(stats.skew(values)),
                     "skew_log1p": float(stats.skew(np.log1p(values)))})
    return pd.DataFrame(rows)


def top_correlations(merged, target="delivery_time_min", k=3):
    """Pearson correlation of every numeric, non-identifier, non-target column with the target."""
    exclude = {"order_id", "customer_id", "restaurant_id", target, "cancelled", "refund_issued"}
    numeric = [c for c in merged.select_dtypes(include="number").columns if c not in exclude]
    corr = merged[numeric].corrwith(merged[target]).dropna()
    order = corr.abs().sort_values(ascending=False).index
    return corr.loc[order].rename("pearson_r").to_frame().head(k)


# ---------------------------------------------------------------- hypothesis tests
def weather_delivery_test(train, sample_size=500, seed=42):
    """Shapiro-Wilk on each weather sample, then t-test or Mann-Whitney U accordingly."""
    clear = train.loc[train["weather"] == "clear", "delivery_time_min"].sample(sample_size, random_state=seed)
    rain = train.loc[train["weather"] == "rain", "delivery_time_min"].sample(sample_size, random_state=seed)
    sw_clear = stats.shapiro(clear)
    sw_rain = stats.shapiro(rain)
    both_normal = bool(sw_clear.pvalue > ALPHA and sw_rain.pvalue > ALPHA)
    if both_normal:
        test = stats.ttest_ind(rain, clear, equal_var=False)
        name = "Welch two-sample t-test"
    else:
        test = stats.mannwhitneyu(rain, clear, alternative="two-sided")
        name = "Mann-Whitney U test"
    return {
        "clear_mean": float(clear.mean()), "rain_mean": float(rain.mean()),
        "clear_median": float(clear.median()), "rain_median": float(rain.median()),
        "shapiro_clear_W": float(sw_clear.statistic), "shapiro_clear_p": float(sw_clear.pvalue),
        "shapiro_rain_W": float(sw_rain.statistic), "shapiro_rain_p": float(sw_rain.pvalue),
        "both_normal": both_normal, "test_name": name,
        "statistic": float(test.statistic), "p_value": float(test.pvalue),
    }


def city_delivery_test(train, use_anova):
    """One-way ANOVA (if normality held) or Kruskal-Wallis across the five cities."""
    groups = [train.loc[train["city"] == c, "delivery_time_min"] for c in CITIES]
    anova = stats.f_oneway(*groups)
    kruskal = stats.kruskal(*groups)
    chosen = anova if use_anova else kruskal
    return {
        "city_means": {c: float(g.mean()) for c, g in zip(CITIES, groups)},
        "test_name": "one-way ANOVA" if use_anova else "Kruskal-Wallis H test",
        "statistic": float(chosen.statistic), "p_value": float(chosen.pvalue),
        "anova_F": float(anova.statistic), "anova_p": float(anova.pvalue),
    }


def payment_cancel_test(train):
    observed = pd.crosstab(train["payment_mode"], train["cancelled"])
    chi2, p, dof, expected = stats.chi2_contingency(observed)
    expected = pd.DataFrame(expected, index=observed.index, columns=observed.columns)
    rates = train.groupby("payment_mode")["cancelled"].mean()
    return {"observed": observed, "expected": expected, "chi2": float(chi2), "p_value": float(p),
            "dof": int(dof), "cancel_rates": rates}


def mean_confidence_interval(values, z=1.96):
    values = np.asarray(values, dtype=float)
    n = len(values)
    mean = values.mean()
    sd = values.std(ddof=1)
    half = z * sd / np.sqrt(n)
    return {"n": n, "mean": float(mean), "sd": float(sd), "low": float(mean - half), "high": float(mean + half)}
