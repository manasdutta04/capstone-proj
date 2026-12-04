"""Customer segmentation helpers: K-Means sweep and the Dunn index from its definition."""
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans

SEED = 42
BEHAVIOUR = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]


def dunn_index(X, labels):
    """Minimum distance between points of different clusters divided by the maximum
    distance between two points of the same cluster (the largest cluster diameter)."""
    D = squareform(pdist(X))
    same = labels[:, None] == labels[None, :]
    max_intra = D[same].max()
    min_inter = D[~same].min()
    return float(min_inter / max_intra)


def kmeans_sweep(X, ks=range(2, 8)):
    """Within-cluster sum of squares and Dunn index for each K."""
    rows, models = [], {}
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
        rows.append({"K": k, "WCSS": float(km.inertia_), "Dunn index": dunn_index(X, km.labels_)})
        models[k] = km
    table = pd.DataFrame(rows)
    table["WCSS drop vs K-1"] = -table["WCSS"].diff()
    return table, models
