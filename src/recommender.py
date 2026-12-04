"""Item-based collaborative filtering with mean-centred cosine similarity."""
import numpy as np
import pandas as pd

MAX_NEIGHBOURS = 10


class ItemBasedCF:
    """Fit on a ratings frame (user_id, restaurant_id, rating) and predict single ratings.

    Prediction for user u and restaurant i: take the restaurants u rated that have a
    positive similarity to i, keep at most 10 with the highest similarity (ties broken by
    smaller restaurant_id), and return
        mean_u + sum(sim * centred rating) / sum(|sim|).
    With no such neighbour the user's mean is returned; for a user with no ratings,
    the global mean.
    """

    def __init__(self, n_users, n_items, k=MAX_NEIGHBOURS):
        self.n_users, self.n_items, self.k = n_users, n_items, k

    def fit(self, ratings):
        u = ratings["user_id"].to_numpy() - 1
        i = ratings["restaurant_id"].to_numpy() - 1
        r = ratings["rating"].to_numpy(dtype=float)

        self.rated = np.zeros((self.n_users, self.n_items), dtype=bool)
        self.rated[u, i] = True
        counts = np.bincount(u, minlength=self.n_users)
        sums = np.bincount(u, weights=r, minlength=self.n_users)
        self.user_mean = np.divide(sums, counts, out=np.full(self.n_users, np.nan), where=counts > 0)
        self.global_mean = float(r.mean())

        # Mean-centred matrix; unrated entries are 0.
        self.centred = np.zeros((self.n_users, self.n_items))
        self.centred[u, i] = r - self.user_mean[u]

        norms = np.linalg.norm(self.centred, axis=0)
        dots = self.centred.T @ self.centred
        denom = np.outer(norms, norms)
        self.similarity = np.divide(dots, denom, out=np.zeros_like(dots), where=denom > 0)
        return self

    def predict(self, user_id, restaurant_id):
        u, i = user_id - 1, restaurant_id - 1
        if not self.rated[u].any():
            return self.global_mean
        candidates = np.flatnonzero(self.rated[u] & (self.similarity[i] > 0))
        candidates = candidates[candidates != i]
        if candidates.size == 0:
            return float(self.user_mean[u])
        sims = self.similarity[i, candidates]
        order = np.lexsort((candidates, -sims))[: self.k]      # highest similarity, then smaller id
        nb, s = candidates[order], sims[order]
        return float(self.user_mean[u] + (s * self.centred[u, nb]).sum() / np.abs(s).sum())

    def recommend(self, user_id, n=5):
        """Top-n unrated restaurants, ordered by prediction (rounded to 6 decimals), then smaller id."""
        u = user_id - 1
        unrated = np.flatnonzero(~self.rated[u]) + 1
        preds = np.array([self.predict(user_id, rid) for rid in unrated])
        order = np.lexsort((unrated, -np.round(preds, 6)))[:n]
        return pd.DataFrame({"restaurant_id": unrated[order], "predicted_rating": preds[order]})
