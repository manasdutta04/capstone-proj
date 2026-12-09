"""Customer segmentation, abnormal-basket detection and item-based recommendations.

Run from the repository root:
    PYTHONPATH=. python scripts/partC_customer_intelligence.py

Writes reports/partC_customer_intelligence.md.
"""
import numpy as np
import pandas as pd
from scipy.stats import skew
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.anomaly import (ANOMALY_FEATURES, impute_median, iqr_flags, isolation_forest_flags, score_flags,
                         zscore_flags)
from src.recommender import MAX_NEIGHBOURS, ItemBasedCF
from src.reporting import md_table, write_report
from src.segmentation import BEHAVIOUR, kmeans_sweep

SEED = 42
REPORT = "reports/partC_customer_intelligence.md"
PANEL_USERS, PANEL_ITEMS = 3000, 80

SEGMENT_PLAYBOOK = {
    "Frequent deal-seekers": "Move them from blanket discounts to a subscription with free delivery: they already "
                             "order often, so a loyalty plan protects margin better than one-off promo codes.",
    "Late-night premium spenders": "Keep more premium restaurants and riders available after 10 pm and promote "
                                   "late-night bundles; their high basket values justify the extra night capacity.",
    "Occasional light users": "Send a well-timed reactivation offer (for example a first-order-of-the-month "
                              "credit) to build the habit; even one extra order a month is a large relative gain.",
}


def name_segments(profile):
    """Name clusters by the behaviour that sets each apart (written for the three-segment solution)."""
    names = {}
    frequent = profile["monthly_orders"].idxmax()
    names[frequent] = "Frequent deal-seekers"
    rest = profile.drop(index=frequent)
    night = rest["late_night_share"].idxmax()
    names[night] = "Late-night premium spenders"
    for idx in profile.index:
        names.setdefault(idx, "Occasional light users" if len(profile) == 3 else f"Segment {idx}")
    return names


def segmentation(report):
    customers = pd.read_csv("data/customers.csv")
    X = StandardScaler().fit_transform(customers[BEHAVIOUR])
    table, models = kmeans_sweep(X)
    best_dunn = int(table.loc[table["Dunn index"].idxmax(), "K"])
    ratio = table["WCSS drop vs K-1"] / table["WCSS drop vs K-1"].shift(-1)
    elbow = int(table.loc[ratio.idxmax(), "K"])
    k = best_dunn
    print(f"K sweep: elbow at K={elbow}, highest Dunn index at K={best_dunn}; chosen K={k}")

    km = models[k]
    customers["segment"] = km.labels_
    profile = customers.groupby("segment")[BEHAVIOUR].mean()
    profile.insert(0, "customers", customers.groupby("segment").size())
    names = name_segments(profile)
    profile.insert(0, "segment name", [names[i] for i in profile.index])
    profile["recommended action"] = [SEGMENT_PLAYBOOK.get(names[i], "") for i in profile.index]

    pca = PCA(random_state=SEED).fit(X)
    evr = pca.explained_variance_ratio_
    assert abs(evr.sum() - 1) < 1e-6, "explained variance ratios do not sum to 1"
    n95 = int(np.searchsorted(np.cumsum(evr), 0.95) + 1)
    centroids = pca.transform(km.cluster_centers_)[:, :2]
    print(f"PCA explained variance {np.round(evr, 4).tolist()}; {n95} components keep 95%")

    s = report
    s.append("## 1. Customer segmentation")
    s.append("The four behavioural columns of `customers.csv` (`monthly_orders`, `avg_order_value_inr`, "
             "`promo_share`, `late_night_share`) are standardised and clustered with K-Means "
             "(`n_init=10`, `random_state=42`) for K = 2 to 7. The Dunn index is computed from its definition in "
             "`src/segmentation.py`: the smallest distance between two customers in different clusters divided by "
             "the largest distance between two customers in the same cluster (higher is better).")
    s.append(md_table(table, digits=4))
    s.append(f"The within-cluster sum of squares falls by {table.loc[1, 'WCSS drop vs K-1']:,.0f} going from K = 2 to "
             f"K = 3 but only by {table.loc[2, 'WCSS drop vs K-1']:,.0f} from 3 to 4 and less after that, so the elbow "
             f"is at **K = {elbow}**. The Dunn index agrees: it peaks at K = {best_dunn} ({table['Dunn index'].max():.3f}) "
             "and collapses to about 0.01 for K = 4, because any fourth cluster has to split a dense group and puts "
             "near-identical customers on either side of a boundary. Both columns point to the same answer, so "
             f"**K = {k}** is chosen.")

    s.append("## 2. Segment profiles")
    s.append(f"Size and mean of every original (unscaled) feature for K = {k}:")
    s.append(md_table(profile.reset_index(), digits=2))
    s.append("Each segment is named by the behaviour that separates it: one group orders far more often and leans "
             "on promo codes; one orders mostly late at night with the largest baskets; and the largest group "
             "orders rarely, with small baskets and little promo use.")

    customers["monthly_spend"] = customers["monthly_orders"] * customers["avg_order_value_inr"]
    value = customers.groupby("segment").agg(customers_=("customer_id", "size"), spend=("monthly_spend", "sum"))
    value["share of customers"] = value["customers_"] / value["customers_"].sum()
    value["share of monthly spend"] = value["spend"] / value["spend"].sum()
    value["spend per customer (INR / month)"] = value["spend"] / value["customers_"]
    value.insert(0, "segment name", [names[i] for i in value.index])
    value = value.drop(columns=["customers_", "spend"]).reset_index(drop=True)
    s.append("**Where the money is.** Monthly spend per customer is estimated as monthly orders x average order "
             "value:")
    s.append(md_table(value, digits=3))
    top = value.loc[value["share of monthly spend"].idxmax()]
    light = value.loc[value["segment name"] == "Occasional light users"]
    s.append(
        f"The {top['segment name'].lower()} bring in {top['share of monthly spend']:.0%} of spend while being "
        f"{top['share of customers']:.0%} of customers"
        + (f", whereas the occasional light users are {light['share of customers'].iloc[0]:.0%} of customers but only "
           f"{light['share of monthly spend'].iloc[0]:.0%} of spend" if len(light) else "")
        + ". This changes the priority of the actions above: protecting the high-spend segment's habit matters "
          "more for revenue than reactivating light users, even though the light users are the larger group.")
    s.append("**PCA on the four standardised features:**")
    pca_tbl = pd.DataFrame({"component": [f"PC{i + 1}" for i in range(len(evr))],
                            "explained variance ratio": evr, "cumulative": np.cumsum(evr)})
    s.append(md_table(pca_tbl, digits=4))
    s.append(f"The ratios sum to {evr.sum():.6f}. **{n95} components** are needed to keep 95 percent of the variance.")
    cent = pd.DataFrame({"segment": [names[i] for i in range(k)], "PC1": centroids[:, 0], "PC2": centroids[:, 1]})
    s.append("Cluster centroids in the first two principal components:")
    s.append(md_table(cent, digits=3))
    s.append("Limitation: PCA only finds linear directions of maximum variance, so it says nothing about which "
             "direction separates the segments, and its components mix all four behaviours, which makes them hard "
             "to explain to a marketing team. With only four input columns it also saves little: "
             f"{n95} of 4 components are needed for 95 percent, so it is useful for a 2-D picture but not as a "
             "compression step.")
    return {"k": k, "elbow": elbow, "value": value, "n95": n95}


def anomalies(report):
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    orders = impute_median(pd.concat([train, test], ignore_index=True), ANOMALY_FEATURES)
    truth_all = pd.read_csv("data/anomaly_truth.csv")["order_id"]
    truth = truth_all[truth_all.isin(orders["order_id"])]
    values = orders["order_value_inr"].to_numpy(dtype=float)
    X = orders[ANOMALY_FEATURES].to_numpy(dtype=float)
    ids = orders["order_id"].to_numpy()

    methods = {
        "z-score on order_value_inr (|z| > 3)": zscore_flags(values),
        "IQR rule on order_value_inr (1.5 x IQR)": iqr_flags(values),
        "isolation forest, 5 features, contamination 0.01": isolation_forest_flags(X, 0.01),
    }
    main = pd.DataFrame([{"method": m, **score_flags(ids, f, truth)} for m, f in methods.items()])
    sens = pd.DataFrame([{"contamination": c, **score_flags(ids, isolation_forest_flags(X, c), truth)}
                         for c in (0.005, 0.01, 0.02)])
    for row in main.itertuples(index=False):
        print(f"{row.method}: flagged {row.flagged}, precision {row.precision:.3f}, recall {row.recall:.3f}, "
              f"F1 {row.F1:.3f}")

    is_anom = orders["order_id"].isin(truth).to_numpy()
    mean_all, sd_all = values.mean(), values.std()
    mean_clean, sd_clean = values[~is_anom].mean(), values[~is_anom].std()
    q1, q3 = np.percentile(values, [25, 75])
    train_skew = float(skew(train["order_value_inr"]))
    best = main.loc[main["F1"].idxmax()]

    s = report
    s.append("## 3. Abnormal-basket detection")
    s.append(f"The detectors run on all {len(orders):,} cleaned orders (training and test files together), with "
             "missing numeric values replaced by the median. "
             f"{len(truth)} of the {len(truth_all)} injected anomalies survive cleaning "
             f"({len(truth_all) - len(truth)} were among the rows removed for impossible values), so recall is "
             f"measured against those {len(truth)}. `anomaly_truth.csv` is used only for scoring.")
    s.append(md_table(main, digits=4))
    s.append("**Isolation-forest sensitivity to the contamination setting:**")
    s.append(md_table(sens, digits=4))
    s.append(
        "The contamination parameter is simply the share of orders the forest is told to flag: at 0.005 it flags "
        "about 60 orders and must miss half the anomalies; at 0.02 it flags about 240 and precision halves. It works "
        "best when the setting matches the true anomaly rate, which in production is not known in advance.")

    s.append("**Which method to deploy**")
    s.append(
        f"Deploy the {best['method'].split(' on ')[0].split(',')[0]} rule: it has the best F1 in the table "
        f"({best['F1']:.3f}; {best['recall']:.0%} recall at {best['precision']:.0%} precision) and is a one-line, "
        "explainable rule. A z-score rule fails when data are strongly skewed and when many extreme values inflate "
        "the mean and standard deviation (masking). Both conditions are present: order value has skewness "
        f"{train_skew:.2f}, and the anomalies raise the mean from INR {mean_clean:,.0f} to {mean_all:,.0f} and the "
        f"standard deviation from {sd_clean:,.0f} to {sd_all:,.0f}, pushing the z = 3 fence to INR "
        f"{mean_all + 3 * sd_all:,.0f} against an IQR fence of {q3 + 1.5 * (q3 - q1):,.0f}. It succeeds only because "
        f"every injected basket exceeds INR {values[is_anom].min():,.0f}; subtler anomalies would be masked, so the "
        "isolation forest should run alongside it.")
    return {"main": main, "best": best, "skew": train_skew}


def recommender(report):
    ratings = pd.read_csv("data/interactions.csv")
    n_users_seen = ratings["user_id"].nunique()
    sparsity_panel = 1 - len(ratings) / (PANEL_USERS * PANEL_ITEMS)
    sparsity_seen = 1 - len(ratings) / (n_users_seen * PANEL_ITEMS)

    fit, held = train_test_split(ratings, test_size=0.2, random_state=SEED)
    cf = ItemBasedCF(PANEL_USERS, PANEL_ITEMS).fit(fit)
    preds = np.array([cf.predict(u, i) for u, i in zip(held["user_id"], held["restaurant_id"])])
    rmse_global = float(np.sqrt(np.mean((held["rating"] - fit["rating"].mean()) ** 2)))
    rmse_item = float(np.sqrt(np.mean((held["rating"] - preds) ** 2)))
    assert rmse_item < rmse_global, "item-based predictor should beat the global mean"
    print(f"recommender sparsity {sparsity_panel:.4f}; held-out RMSE global mean {rmse_global:.4f}, "
          f"item-based {rmse_item:.4f}")

    full = ItemBasedCF(PANEL_USERS, PANEL_ITEMS).fit(ratings)
    lists = []
    for user in (1, 2, 3):
        rec = full.recommend(user)
        already = set(ratings.loc[ratings["user_id"] == user, "restaurant_id"])
        assert not already & set(rec["restaurant_id"]), "recommended an already-rated restaurant"
        lists.append((user, len(already), full.user_mean[user - 1], rec))
        print(f"user {user}: {rec['restaurant_id'].tolist()}")

    s = report
    s.append("## 4. Item-based restaurant recommender")
    s.append(f"`interactions.csv` holds {len(ratings):,} ratings from {n_users_seen:,} of the panel's {PANEL_USERS:,} users "
             f"on {PANEL_ITEMS} restaurants. Sparsity of the full {PANEL_USERS:,} x {PANEL_ITEMS} panel is "
             f"**{sparsity_panel:.4f}** ({sparsity_seen:.4f} counting only users who rated something): a typical "
             f"user has rated about {len(ratings) / n_users_seen:.1f} of the {PANEL_ITEMS} restaurants.")
    s.append(
        "Method (`src/recommender.py`): 20 percent of the ratings are held out at random (`random_state=42`). The "
        "user-restaurant matrix is built from the training ratings, each user's ratings are centred on that user's "
        "own training mean, unrated cells are 0, and item-item cosine similarity is computed between the centred "
        "restaurant columns. **Neighbour rule:** to predict user u on restaurant i, take the restaurants u rated in "
        f"training that have positive similarity to i, keep at most {MAX_NEIGHBOURS} with the highest similarity "
        "(ties broken by the smaller restaurant_id), and predict mean_u + sum(sim x centred rating) / sum(|sim|). "
        "With no positive neighbour the prediction is the user's mean; a user with no training ratings gets the "
        "global training mean. Similarities and means come from the 80 percent training ratings only.")
    s.append(md_table(pd.DataFrame([
        {"predictor": "global training mean", "held-out RMSE": rmse_global},
        {"predictor": "item-based collaborative filtering", "held-out RMSE": rmse_item},
    ]), digits=4))
    s.append(
        f"The item-based predictor is lower by {rmse_global - rmse_item:.3f} stars. It wins because ratings follow "
        "taste groups (people who like one restaurant of a cuisine family like the others), and centring removes "
        "each user's personal scale. The gain is limited by the {:.0%} sparsity: with only about seven ratings per "
        "user, many held-out pairs have few or no positively similar neighbours among the user's own ratings, and "
        "those predictions fall back to the user's mean.".format(sparsity_panel))
    s.append("**Top-5 recommendations** (model refitted on all ratings; restaurants the user has already rated anywhere "
             "in `interactions.csv` are excluded; ordered by predicted rating rounded to 6 decimals, ties by smaller "
             "restaurant_id):")
    for user, n_rated, mean, rec in lists:
        rec = rec.copy()
        rec.insert(0, "rank", range(1, len(rec) + 1))
        s.append(f"User {user} ({n_rated} ratings, mean {mean:.2f}):")
        s.append(md_table(rec, digits=4))
    user, n_rated, mean, _ = lists[2]
    own = ratings[ratings["user_id"] == user].sort_values("restaurant_id")
    unrated = [rid for rid in range(1, PANEL_ITEMS + 1) if rid not in set(own["restaurant_id"])]
    pred_counts = pd.Series([round(full.predict(user, rid), 4) for rid in unrated]).value_counts()
    top_value = pred_counts.index.max()
    rated_text = ", ".join(f"restaurant {r.restaurant_id} ({r.rating} stars)" for r in own.itertuples())
    s.append(
        f"User {user} is the sparse case: only {n_rated} ratings ({rated_text}), mean {mean:.2f}. With so few rated "
        "restaurants most candidates have at most one positively similar neighbour, and with a single neighbour "
        "the formula collapses to mean + centred rating, i.e. exactly that neighbour's rating. "
        f"{pred_counts.get(round(mean, 4), 0)} candidates have no positive neighbour and get the user's mean "
        f"({mean:.2f}); {pred_counts[top_value]} candidates have only the {top_value:.0f}-star restaurant as "
        f"neighbour and are all predicted at exactly {top_value:.1f}. That {pred_counts[top_value]}-way tie at the "
        "top is decided by the smaller-restaurant_id rule, which is why the list is simply the lowest ids. This is "
        "the cold-start weakness of item-based filtering: the list reflects one past rating, not real "
        "preference, and a popularity or content-based fallback would serve such users better.")
    return {"global": rmse_global, "item": rmse_item, "sparsity": sparsity_panel,
            "per_user": len(ratings) / n_users_seen}


def main():
    report = ["# Customer intelligence: segments, abnormal baskets and recommendations",
              "Generated by `scripts/partC_customer_intelligence.py`."]
    seg = segmentation(report)
    anom = anomalies(report)
    rec = recommender(report)
    top = seg["value"].loc[seg["value"]["share of monthly spend"].idxmax()]
    iforest = anom["main"].iloc[2]
    findings = [
        "## Key findings",
        "\n".join([
            f"- **Three customer segments, clearly separated:** the elbow and the Dunn index both choose K = {seg['k']}, "
            "matching three distinct habits: frequent promo-driven ordering, late-night premium ordering, and "
            "occasional light use.",
            f"- **Value is concentrated:** the {top['segment name'].lower()} are {top['share of customers']:.0%} of "
            f"customers but {top['share of monthly spend']:.0%} of monthly spend, so they are the segment to protect "
            "first.",
            f"- **Abnormal baskets are easy to catch here, for the wrong reason:** the z-score rule catches all "
            f"injected anomalies (F1 {anom['best']['F1']:.2f}) only because they are so extreme; with order-value "
            f"skewness of {anom['skew']:.1f} it would mask subtler fraud, so the isolation forest (F1 "
            f"{iforest['F1']:.3f}) is the safer partner rule.",
            f"- **Recommendations beat the average, modestly:** item-based filtering cuts held-out error from "
            f"{rec['global']:.3f} to {rec['item']:.3f} stars; with only about {rec['per_user']:.1f} ratings per user "
            f"({rec['sparsity']:.0%} sparsity) the gain is real but limited, and new users fall back to generic lists.",
        ]),
    ]
    closing = [
        "## 5. Putting the three analyses together",
        "\n".join([
            "- **Link the rating panel to customers before personalising further.** In this data the recommender's "
            "`user_id` is deliberately not the `customer_id` of `customers.csv`, so segments cannot be used yet. "
            "Once the two are joined in production, cold-start users like user 3 could get the most popular "
            "restaurants within their behavioural segment instead of the lowest restaurant ids, fixing the "
            "weakest part of the recommender.",
            "- **Treat anomaly flags as a review queue, not a block.** A very large basket can just as easily be a party "
            "order as fraud, so a flagged order should get a quick confirmation rather than an automatic "
            "rejection. The one hard rule already exists in the help centre: cash on delivery is not allowed above "
            "INR 3,000 (ZPOL-PY-02), so a large cash basket can be blocked outright.",
            "- **Re-run segmentation quarterly.** Segment sizes and spend shares are the early signal that a "
            "promotion is changing behaviour; a growing deal-seeker share with flat spend per customer would mean "
            "discounts are buying orders rather than loyalty.",
        ]),
    ]
    report[2:2] = findings
    report.extend(closing)
    write_report(REPORT, report)
    print(f"report written to {REPORT}")


if __name__ == "__main__":
    main()
