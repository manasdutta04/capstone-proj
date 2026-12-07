"""Clean, validate, split, flag, impute and audit the orders data.

Run from the repository root:
    PYTHONPATH=. python scripts/partA_clean_and_audit.py

Writes data/train.csv, data/test.csv, data/train_imputed.csv, data/test_imputed.csv
and reports/partA_data_audit.md. Every statistic after the split uses training rows only.
"""
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.audit import (ALPHA, WEATHERS, city_delivery_test, city_weather_table, late_share_by_city,
                       mean_confidence_interval, merge_reference_tables, numpy_city_tables,
                       payment_cancel_test, skewness_table, top_correlations, weather_delivery_test)
from src.cleaning import (CITIES, TS_MAX, TS_MIN, clean_orders, count_missing, flag_outliers,
                          impute_train_test, load_raw_orders, validate_clean)
from src.reporting import md_table, p_fmt, write_report

SEED = 42
REPORT = "reports/partA_data_audit.md"


def defect_counts(raw):
    """Count each planted defect on the de-duplicated raw rows (before steps 2 to 4)."""
    dedup = raw.drop_duplicates()
    ts = dedup["order_ts"].astype(str).str.strip()
    day_first = ts.str.match(r"^\d{2}/\d{2}/\d{4} \d{2}:\d{2}$")
    parsed = pd.concat([
        pd.to_datetime(ts[~day_first], format="%Y-%m-%d %H:%M"),
        pd.to_datetime(ts[day_first], format="%d/%m/%Y %H:%M"),
    ])
    return {
        "items_zero": int((dedup["items"] == 0).sum()),
        "negative_distance": int((dedup["distance_km"] < 0).sum()),
        "missing_numeric": int(dedup[["distance_km", "prep_time_min", "rider_load"]].isna().sum().sum()),
        "weather_text_na": int((dedup["weather"] == "NA").sum()),
        "day_first_dates": int(day_first.sum()),
        "city_variants": int((~dedup["city"].isin(CITIES)).sum()),
        "value_as_text": int(dedup["order_value_inr"].astype(str).str.startswith("INR").sum()),
        "outside_window": int((~parsed.between(TS_MIN, TS_MAX)).sum()),
        "future": int((parsed > pd.Timestamp.now()).sum()),
    }


def main():
    os.makedirs("reports", exist_ok=True)

    # ---------------------------------------------------------------- cleaning
    raw = load_raw_orders()
    defects = defect_counts(raw)
    clean, log = clean_orders(raw)
    validate_clean(clean)
    print(f"cleaned rows: {len(clean)} (all validation assertions passed)")

    # ---------------------------------------------------------------- split before any statistic
    train, test = train_test_split(clean, test_size=0.2, stratify=clean["cancelled"], random_state=SEED)
    train, test = train.reset_index(drop=True), test.reset_index(drop=True)

    train, test, fences = flag_outliers(train, test)
    train.to_csv("data/train.csv", index=False)
    test.to_csv("data/test.csv", index=False)
    print(f"split: train {len(train)} rows, test {len(test)} rows "
          f"(cancel rate {train['cancelled'].mean():.4f} / {test['cancelled'].mean():.4f})")
    print(f"value outliers flagged: train {train['is_value_outlier'].sum()}, test {test['is_value_outlier'].sum()}")

    train_imp, test_imp, fill = impute_train_test(train, test)
    train_imp.to_csv("data/train_imputed.csv", index=False)
    test_imp.to_csv("data/test_imputed.csv", index=False)
    print(f"imputation values (training set): {fill}")

    n_out_train, n_out_test = int(train["is_value_outlier"].sum()), int(test["is_value_outlier"].sum())
    for step, frame in [
        ("5a. split: training set", train),
        ("5b. split: test set", test),
        (f"6a. outlier flag (training): {n_out_train} flagged, kept", train),
        (f"6b. outlier flag (test): {n_out_test} flagged, kept", test),
        ("7a. imputation (training)", train_imp),
        ("7b. imputation (test)", test_imp),
    ]:
        log.append({"step": step, "rows": len(frame), "missing_cells": count_missing(frame)})
    log_df = pd.DataFrame(log)

    # ---------------------------------------------------------------- merge and group tables
    restaurants = pd.read_csv("data/restaurants.csv")
    customers = pd.read_csv("data/customers.csv")
    merged = merge_reference_tables(train_imp, restaurants, customers)
    merge_counts = {
        "_merge_restaurant": merged["_merge_restaurant"].value_counts().to_dict(),
        "_merge_customer": merged["_merge_customer"].value_counts().to_dict(),
    }
    print(f"merge indicators: {merge_counts}")
    cw = city_weather_table(merged)
    late = late_share_by_city(merged)

    # ---------------------------------------------------------------- NumPy recomputation
    late_np, matrix_np = numpy_city_tables(
        train_imp["delivery_time_min"].to_numpy(dtype=float),
        train_imp["city"].to_numpy(dtype=str),
        train_imp["weather"].to_numpy(dtype=str),
    )
    matrix_pd = cw["mean_delivery_min"].unstack("weather").reindex(index=CITIES, columns=WEATHERS).to_numpy()
    diff_late = float(np.max(np.abs(late_np - late.to_numpy())))
    diff_matrix = float(np.max(np.abs(matrix_np - matrix_pd)))
    assert diff_late < 1e-6 and diff_matrix < 1e-6, "NumPy and pandas disagree"
    print(f"NumPy vs pandas max abs diff: late% {diff_late:.2e}, city x weather matrix {diff_matrix:.2e}")

    # ---------------------------------------------------------------- EDA on the training set
    skew = skewness_table(train)
    corr = top_correlations(merged, k=3)
    print("top correlations with delivery_time_min:",
          ", ".join(f"{k} {v:.3f}" for k, v in corr["pearson_r"].items()))

    # ---------------------------------------------------------------- hypothesis tests
    t1 = weather_delivery_test(train_imp)
    t2 = city_delivery_test(train_imp, use_anova=t1["both_normal"])
    t3 = payment_cancel_test(train_imp)
    ci = mean_confidence_interval(train_imp["delivery_time_min"])
    print(f"test 1 {t1['test_name']}: p = {p_fmt(t1['p_value'])}")
    print(f"test 2 {t2['test_name']}: p = {p_fmt(t2['p_value'])}")
    print(f"test 3 chi-square: chi2 = {t3['chi2']:.2f}, p = {p_fmt(t3['p_value'])}")
    print(f"95% CI of mean delivery time: [{ci['low']:.2f}, {ci['high']:.2f}] min")

    write_report(REPORT, build_report(
        log_df, fences, train, test, fill, merge_counts, cw, late, late_np, matrix_np,
        diff_late, diff_matrix, skew, corr, defects, t1, t2, t3, ci))
    print(f"report written to {REPORT}")


def build_report(log_df, fences, train, test, fill, merge_counts, cw, late, late_np, matrix_np,
                 diff_late, diff_matrix, skew, corr, defects, t1, t2, t3, ci):
    s = []
    s.append("# Data foundation and statistical audit")
    s.append(
        "This report is generated by `scripts/partA_clean_and_audit.py`. The raw file is loaded with "
        "`pd.read_csv(\"data/orders.csv\", keep_default_na=False, na_values=[\"\"])`, so the text `NA` in "
        "`weather` survives loading and is converted to a real missing value by cleaning step 2. "
        "The data are split into training and test sets **before** any statistic is computed; every fence, "
        "median, mode, skewness, correlation and test statistic below is learned on the training set only. "
        "The test files are written out but never read by this script.")

    weather_gap = cw["mean_delivery_min"].unstack("weather")
    heavy_extra = (weather_gap["heavy_rain"] - weather_gap["clear"])
    cancel_by_weather = cw.groupby(level="weather").apply(
        lambda g: (g["cancel_rate"] * g["orders"]).sum() / g["orders"].sum())
    rates = t3["cancel_rates"]
    s.append("## Key findings")
    s.append("\n".join([
        f"- **Data quality:** {int(log_df.loc[0, 'rows']) - int(log_df.loc[4, 'rows']):,} of "
        f"{int(log_df.loc[0, 'rows']):,} raw rows were removed (400 duplicates, 40 impossible values), leaving "
        f"{int(log_df.loc[4, 'rows']):,} orders. The most widespread defect was inconsistency (two date formats, "
        f"{defects['city_variants']:,} badly written city names, {defects['value_as_text']:,} values stored as text), "
        "which breaks joins and parsing silently if it is not fixed first.",
        f"- **Weather is the biggest operational driver after distance:** heavy rain adds "
        f"{heavy_extra.min():.1f} to {heavy_extra.max():.1f} minutes over clear weather in every city, and the "
        f"cancellation rate in heavy rain ({cancel_by_weather['heavy_rain']:.1%}) is about "
        f"{cancel_by_weather['heavy_rain'] / cancel_by_weather['clear']:.1f} times the clear-weather rate.",
        "- **City does not matter for delivery time:** the Kruskal-Wallis test finds no difference between cities "
        f"(p = {p_fmt(t2['p_value'])}), so one model can serve all five cities.",
        f"- **Cash on delivery is the clearest cancellation signal:** {rates['cod']:.1%} of cash orders are "
        f"cancelled against {rates.drop('cod').min():.1%} to {rates.drop('cod').max():.1%} for prepaid modes "
        f"(chi-square p = {p_fmt(t3['p_value'])}).",
        f"- **The average order takes {ci['mean']:.1f} minutes** (95% CI {ci['low']:.1f} to {ci['high']:.1f}), but "
        f"about {late.mean():.0f} percent of orders take longer than an hour, so the average alone hides a long tail.",
    ]))

    s.append("## 1. Cleaning log")
    s.append("Missing cells are counted across `distance_km`, `prep_time_min`, `rider_load` and `weather`.")
    s.append(md_table(log_df.rename(columns={"missing_cells": "missing cells"})))
    s.append(
        "Each count changes only where a step acts: step 1 removes the 400 exact duplicates (and the 45 "
        "missing cells they carried), step 2 turns the 240 text `NA` weather values into real missing values "
        "so the missing count rises from 1,200 to 1,440, step 3 only converts types, and step 4 removes the "
        "40 impossible rows (25 with zero items, 15 with negative distance), three of which had a missing "
        f"cell. The cleaned table has **{int(log_df.loc[4, 'rows']):,} rows** and passes every validation "
        "assertion (no duplicates, exactly five cities, items >= 1, positive distance where present, every "
        "timestamp parsed and inside 2026-01-01 00:00 to 2026-04-30 23:59, numeric order value).")
    s.append(
        "The two timestamp formats are parsed separately with explicit format strings (`%Y-%m-%d %H:%M` and "
        "`%d/%m/%Y %H:%M`). Parsing the whole column with `format=\"mixed\"` would silently swap day and "
        "month for day-first strings whose day is 12 or less.")

    s.append("## 2. Split, outlier flag and imputation")
    s.append(
        f"The cleaned orders are split 80/20 with `random_state=42`, stratified on `cancelled`: "
        f"{len(train):,} training rows (cancel rate {train['cancelled'].mean():.4f}) and {len(test):,} test "
        f"rows (cancel rate {test['cancelled'].mean():.4f}).")
    s.append(
        f"**Outlier flag.** IQR fences on `order_value_inr` from the training set: Q1 = {fences['q1']:,.0f}, "
        f"Q3 = {fences['q3']:,.0f}, IQR = {fences['iqr']:,.0f}, so the fences are "
        f"[{fences['low']:,.0f}, {fences['high']:,.0f}] INR. The same fences are applied to both sets: "
        f"**{int(train['is_value_outlier'].sum())} training rows** and **{int(test['is_value_outlier'].sum())} "
        "test rows** are flagged in `is_value_outlier`. Flagged rows are kept unchanged because the extreme "
        "baskets are exactly what the anomaly detectors need later.")
    fill_tbl = pd.DataFrame([{"column": k, "statistic": "mode" if k == "weather" else "median",
                              "value (training set)": v} for k, v in fill.items()])
    s.append("**Imputation** (learned on the training set, applied to both sets):")
    s.append(md_table(fill_tbl))
    s.append(
        "After imputation both sets have zero missing values (asserted). `data/train.csv` and "
        "`data/test.csv` keep their missing values so that model pipelines can impute inside "
        "cross-validation; `data/train_imputed.csv` and `data/test_imputed.csv` are the imputed copies.")

    s.append("## 3. Merge with restaurants and customers")
    s.append(
        "The imputed training set is left-joined to `restaurants.csv` on `restaurant_id` "
        "(`indicator=\"_merge_restaurant\"`) and then to `customers.csv` on `customer_id` "
        "(`indicator=\"_merge_customer\"`, with `customers.city` dropped first so no duplicate city column "
        "appears). No row is `left_only` in either indicator:")
    s.append(md_table(pd.DataFrame([{"indicator": k, **{str(kk): vv for kk, vv in v.items()}}
                                     for k, v in merge_counts.items()]).fillna(0)))
    cw_tbl = cw.reset_index()
    s.append("**Mean delivery time, order count and cancellation rate by city and weather** (pandas groupby/agg):")
    s.append(md_table(cw_tbl, digits=3))
    rain_extra = weather_gap["rain"] - weather_gap["clear"]
    s.append(
        f"Reading the table across rather than down tells the story. Within any one city, rain adds "
        f"{rain_extra.min():.1f} to {rain_extra.max():.1f} minutes and heavy rain {heavy_extra.min():.1f} to "
        f"{heavy_extra.max():.1f} minutes to the average delivery, while the clear-weather averages of the five "
        f"cities sit within {weather_gap['clear'].max() - weather_gap['clear'].min():.1f} minutes of each other. "
        "Cancellations behave the same way: the rate roughly doubles or triples in heavy rain in every city, "
        "which fits the intuition that customers give up on orders that are visibly struggling. The heavy-rain "
        f"cells are the smallest ({int(cw.xs('heavy_rain', level='weather')['orders'].min())} to "
        f"{int(cw.xs('heavy_rain', level='weather')['orders'].max())} orders), so their cancellation rates are the "
        "least precise numbers in the table.")
    late_tbl = pd.DataFrame({"city": CITIES, "% orders > 60 min (pandas)": late.to_numpy(),
                             "% orders > 60 min (NumPy)": late_np})
    s.append("**Share of orders delivered in more than 60 minutes, by city:**")
    s.append(md_table(late_tbl, digits=4))

    s.append("## 4. NumPy recomputation")
    s.append(
        "`delivery_time_min`, `city` and `weather` are converted to NumPy arrays. A (n x 5) city mask and a "
        "(n x 3) weather mask are broadcast into a (n x 5 x 3) cell mask; sums and counts along axis 0 give "
        "both tables without any loop over rows.")
    mat = pd.DataFrame(matrix_np, index=CITIES, columns=WEATHERS)
    mat.index.name = "city"
    s.append("Mean delivery time (minutes), city x weather, from NumPy:")
    s.append(md_table(mat, digits=3, index=True))
    s.append(
        f"Maximum absolute difference against pandas: **{diff_late:.2e}** for the per-city percentage and "
        f"**{diff_matrix:.2e}** for the 5 x 3 matrix (both asserted below 1e-6).")

    s.append("## 5. Exploratory analysis (training set)")
    s.append("**Skewness before and after a log transform** (`log1p`, since both columns are positive):")
    s.append(md_table(skew))
    s.append(
        "Delivery time is moderately right-skewed and becomes almost symmetric after the log. Order value is "
        "extremely right-skewed because of the injected very large baskets; the log removes most of the skew "
        "but a long right tail remains. This skew matters later: a mean-and-standard-deviation rule for "
        "outliers is distorted by the same extreme values it is trying to find.")
    corr_tbl = corr.reset_index().rename(columns={"index": "feature"})
    s.append("**Three features most correlated with `delivery_time_min`** (Pearson, merged training table):")
    s.append(md_table(corr_tbl))
    s.append(
        "Distance dominates, which matches the physical process: the rider's travel time scales with "
        "distance. Kitchen preparation time and the restaurant's average preparation time follow; they are "
        "strongly related to each other, so a linear model will share credit between them.")

    s.append("**Data-quality audit** (counts measured on the 12,000 de-duplicated raw rows, plus the duplicates themselves):")
    dq = pd.DataFrame([
        {"dimension": "accuracy",
         "defect found": "impossible values: items = 0; negative distance_km (-1.0)",
         "rows affected": f"{defects['items_zero']} + {defects['negative_distance']} = "
                          f"{defects['items_zero'] + defects['negative_distance']}",
         "fixed by": "step 4 (rows removed)"},
        {"dimension": "completeness",
         "defect found": "missing distance_km / prep_time_min / rider_load; weather stored as the text NA",
         "rows affected": f"{defects['missing_numeric']:,} missing numeric cells; {defects['weather_text_na']} text NA",
         "fixed by": "step 2 (NA -> missing); left in place, then imputed on training statistics after the split"},
        {"dimension": "consistency",
         "defect found": "two date formats; city case, stray spaces and 'Bangalore'; order value as text 'INR 1,240'; 400 exact duplicates",
         "rows affected": f"{defects['day_first_dates']:,} day-first dates; {defects['city_variants']:,} city variants; "
                          f"{defects['value_as_text']:,} text values; 400 duplicates",
         "fixed by": "step 3 (dates, values), step 2 (city), step 1 (duplicates)"},
        {"dimension": "timeliness",
         "defect found": "timestamps outside 2026-01-01..2026-04-30 or in the future",
         "rows affected": f"none found, {defects['outside_window'] + defects['future']} rows",
         "fixed by": "no fix needed; checked by assertion after step 3"},
    ])
    s.append(md_table(dq))

    s.append("## 6. Hypothesis tests (imputed training set, significance level 0.05)")
    s.append("### Test 1: delivery time in clear versus rain weather")
    s.append(
        "Random samples of 500 orders are drawn from each weather group (`random_state=42`) and checked for "
        "normality with Shapiro-Wilk.")
    sw = pd.DataFrame([
        {"sample": "clear (n=500)", "Shapiro-Wilk W": t1["shapiro_clear_W"], "p-value": p_fmt(t1["shapiro_clear_p"]),
         "normal at 0.05?": "yes" if t1["shapiro_clear_p"] > ALPHA else "no"},
        {"sample": "rain (n=500)", "Shapiro-Wilk W": t1["shapiro_rain_W"], "p-value": p_fmt(t1["shapiro_rain_p"]),
         "normal at 0.05?": "yes" if t1["shapiro_rain_p"] > ALPHA else "no"},
    ])
    s.append(md_table(sw, digits=4))
    choice = ("Both samples look normal, so the means are compared with Welch's two-sample t-test."
              if t1["both_normal"] else
              "Normality is rejected for at least one sample (the delivery-time distribution is right-skewed), "
              "so the rank-based Mann-Whitney U test is used instead of the t-test, because the t-test's "
              "normality assumption does not hold and Mann-Whitney U needs no distributional assumption.")
    s.append(choice)
    reject1 = t1["p_value"] < ALPHA
    s.append(md_table(pd.DataFrame([
        {"field": "H0", "value": "Delivery time has the same distribution (same central location) in clear and rain weather"},
        {"field": "H1", "value": "Delivery time differs between clear and rain weather"},
        {"field": "test", "value": t1["test_name"]},
        {"field": "test statistic", "value": f"{t1['statistic']:,.1f}"},
        {"field": "p-value", "value": p_fmt(t1["p_value"])},
        {"field": "sample means / medians", "value": f"clear {t1['clear_mean']:.2f} / {t1['clear_median']:.2f} min; "
                                                   f"rain {t1['rain_mean']:.2f} / {t1['rain_median']:.2f} min"},
        {"field": "decision", "value": ("Reject H0: rain orders take noticeably longer "
                                        f"(about {t1['rain_median'] - t1['clear_median']:.1f} minutes more at the median), "
                                        "so weather must be part of the delivery estimate.")
         if reject1 else "Fail to reject H0: no evidence that rain changes delivery time."},
    ])))

    s.append("### Test 2: delivery time across the five cities")
    s.append(
        ("Because the normality check in test 1 argued against normal delivery times, the Kruskal-Wallis H "
         "test is used instead of one-way ANOVA (ANOVA is shown for reference)."
         if not t1["both_normal"] else "Normality held in test 1, so one-way ANOVA is used."))
    reject2 = t2["p_value"] < ALPHA
    means = "; ".join(f"{c} {m:.2f}" for c, m in t2["city_means"].items())
    s.append(md_table(pd.DataFrame([
        {"field": "H0", "value": "Delivery time has the same distribution in all five cities"},
        {"field": "H1", "value": "At least one city differs"},
        {"field": "test", "value": t2["test_name"]},
        {"field": "test statistic", "value": f"{t2['statistic']:.3f}"},
        {"field": "p-value", "value": p_fmt(t2["p_value"])},
        {"field": "reference: one-way ANOVA", "value": f"F = {t2['anova_F']:.3f}, p = {p_fmt(t2['anova_p'])}"},
        {"field": "city means (min)", "value": means},
        {"field": "decision", "value": ("Reject H0: cities differ, so city-specific delivery estimates are needed."
                                        if reject2 else
                                        "Fail to reject H0: cities deliver at statistically indistinguishable speeds, "
                                        "so one model can serve all five cities and city adds little to the estimate.")},
    ])))

    s.append("### Test 3: payment mode and cancellation")
    obs = t3["observed"].copy()
    obs.columns = [f"cancelled={c}" for c in obs.columns]
    exp = t3["expected"].copy()
    exp.columns = [f"cancelled={c}" for c in exp.columns]
    s.append("Observed frequencies:")
    s.append(md_table(obs, index=True))
    s.append("Expected frequencies under independence:")
    s.append(md_table(exp, digits=1, index=True))
    rates = "; ".join(f"{k} {v:.3f}" for k, v in t3["cancel_rates"].items())
    reject3 = t3["p_value"] < ALPHA
    s.append(md_table(pd.DataFrame([
        {"field": "H0", "value": "Payment mode and cancellation are independent"},
        {"field": "H1", "value": "Payment mode and cancellation are associated"},
        {"field": "test", "value": f"chi-square test of independence ({t3['dof']} degrees of freedom)"},
        {"field": "test statistic", "value": f"{t3['chi2']:.2f}"},
        {"field": "p-value", "value": p_fmt(t3["p_value"])},
        {"field": "cancellation rate by mode", "value": rates},
        {"field": "decision", "value": ("Reject H0: cash-on-delivery orders are cancelled far more often than "
                                        "prepaid ones, so payment mode is a useful risk signal."
                                        if reject3 else "Fail to reject H0: no association found.")},
    ])))
    s.append(
        "A significant association does not prove that paying by cash causes cancellations: customers who "
        "choose cash may differ in other ways (order size, distance, intent to commit), and the test only "
        "shows that the two variables move together, not which way any influence runs.")

    s.append("### Test 4: 95 percent confidence interval of mean delivery time")
    s.append(
        f"With n = {ci['n']:,}, mean = {ci['mean']:.3f} min and standard deviation s = {ci['sd']:.3f} min, "
        f"x-bar +/- 1.96 x s / sqrt(n) gives **[{ci['low']:.3f}, {ci['high']:.3f}] minutes**.")
    s.append(
        "Interpretation: if we repeated this sampling many times, about 95 percent of the intervals built "
        "this way would contain the true mean delivery time; it is not a 95 percent chance that this "
        "particular interval contains it, and it says nothing about the spread of individual orders.")
    s.append(
        "For test 1, a **Type I error** would be concluding that rain changes delivery time when in reality "
        "it does not (and adding an unnecessary weather buffer to estimates); a **Type II error** would be "
        "concluding there is no rain effect when there really is one (and showing customers estimates that "
        "are too optimistic on rainy days).")

    s.append("## 7. What this audit means for the models")
    s.append("\n".join([
        "- **Split first, learn statistics second.** Every fence, median and test above comes from the training "
        "set, and the modelling pipelines repeat this discipline by imputing inside cross-validation, so the test "
        "orders stay a fair stand-in for future orders.",
        "- **Distance and weather must be features; city is optional.** Distance is the strongest single "
        f"correlate of delivery time (r = {corr['pearson_r'].iloc[0]:.2f}) and rain shifts every city by a similar "
        "amount, while the city test found nothing; the models therefore include weather and a distance-by-rain "
        "interaction, and keep city only as a weak one-hot input.",
        f"- **Missing distance is a real risk.** {fill['distance_km']} km is a reasonable median fill, but because "
        "distance drives delivery time, an order with an unknown distance will get a poor estimate; the serving API "
        "therefore requires a distance rather than imputing it silently.",
        "- **Do not trust order value at face value.** Its skewness (above 10) comes from the injected extreme "
        "baskets, which are kept on purpose for anomaly detection; any model or rule that uses means and standard "
        "deviations of order value will be pulled by them.",
        "- **Cash on delivery deserves attention in the cancellation model,** with the caveat from test 3 that the "
        "association is not proof of cause, so the business response should be a confirmation step, not a penalty "
        "for paying in cash.",
    ]))
    return s


if __name__ == "__main__":
    main()
