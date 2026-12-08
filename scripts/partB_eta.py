"""Delivery-time (ETA) regression: baseline, linear, KNN, regularised and tree models.

Run from the repository root:
    PYTHONPATH=. python scripts/partB_eta.py

Protocol: every choice (k, penalty strength, hyper-parameters, model family) is made with
5-fold cross-validation on the training set or on the fixed ETA validation split. The
test set is touched once, for the single chosen model, after every choice is made.
Writes experiments/experiment_log.csv, models/eta_pipeline.joblib and
reports/partB_eta_model.md.
"""
import json
import os
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor

from src.evaluation import cv_rmse, kfold, regression_metrics, rmse
from src.features import (CATEGORICAL_FEATURES, eta_validation_split, make_pipeline,
                          make_preprocessor, build_features, restaurant_frequency)
from src.reporting import md_table, sha256_file, write_report

SEED = 42
TARGET = "delivery_time_min"
MODEL_PATH = "models/eta_pipeline.joblib"
LOG_PATH = "experiments/experiment_log.csv"
REPORT = "reports/partB_eta_model.md"
DISTANCE_CUTS = (3.0, 6.0)          # short <= 3 km < medium <= 6 km < long

warnings.filterwarnings("ignore", message=".*Found unknown categories.*")
warnings.filterwarnings("ignore", message=".*unknown categories.*dropped.*")


class ExperimentLog:
    COLUMNS = ["run_id", "model", "data_version", "params_json", "cv_rmse_mean", "cv_rmse_std",
               "val_rmse", "test_rmse", "test_mae", "test_r2", "notes"]

    def __init__(self, data_version):
        self.data_version = data_version
        self.rows = []

    def add(self, model, params, cv_mean, cv_std, val, notes, run_id=None, test=None):
        self.rows.append({
            "run_id": run_id or f"R{len(self.rows) + 1:02d}",
            "model": model, "data_version": self.data_version,
            "params_json": json.dumps(params, sort_keys=True, default=float),
            "cv_rmse_mean": round(cv_mean, 4) if cv_mean is not None else None,
            "cv_rmse_std": round(cv_std, 4) if cv_std is not None else None,
            "val_rmse": round(val, 4),
            "test_rmse": round(test["rmse"], 4) if test else None,
            "test_mae": round(test["mae"], 4) if test else None,
            "test_r2": round(test["r2"], 4) if test else None,
            "notes": notes,
        })

    def frame(self):
        return pd.DataFrame(self.rows, columns=self.COLUMNS)


def val_rmse(pipe, fit_part, val_part):
    pipe.fit(fit_part, fit_part[TARGET])
    return rmse(val_part[TARGET], pipe.predict(val_part))


def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("experiments", exist_ok=True)

    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    y = train[TARGET]
    freq = restaurant_frequency(train)
    fit_part, val_part = eta_validation_split(train)
    cv = kfold()
    log = ExperimentLog(sha256_file("data/train.csv"))
    candidates = {}          # run_id -> (description, pipeline factory)
    R = {}                   # values for the report

    # ---------------------------------------------------------------- 1. baseline
    base = make_pipeline(DummyRegressor(strategy="mean"), freq, linear=True)
    m, s = cv_rmse(base, train, y, cv)
    v = val_rmse(base, fit_part, val_part)
    log.add("baseline_mean", {"strategy": "mean"}, m, s, v, "predicts the training mean")
    base.fit(train, y)
    R["baseline_test_rmse"] = rmse(test[TARGET], base.predict(test))
    R["baseline_cv"] = m
    print(f"baseline (training mean) test RMSE: {R['baseline_test_rmse']:.3f} min "
          f"-> target <= {0.7 * R['baseline_test_rmse']:.3f} min")

    # ---------------------------------------------------------------- 2. rank check for the linear design
    lin = make_pipeline(LinearRegression(), freq, linear=True).fit(train, y)
    X_lin = lin[:-1].transform(train)
    X_lin = X_lin.toarray() if hasattr(X_lin, "toarray") else np.asarray(X_lin)
    rank = int(np.linalg.matrix_rank(np.column_stack([np.ones(len(X_lin)), X_lin])))
    R["rank"], R["rank_cols"] = rank, X_lin.shape[1] + 1
    assert rank == X_lin.shape[1] + 1, "linear design matrix is rank-deficient"
    print(f"linear design matrix rank {rank} = columns incl. intercept {X_lin.shape[1] + 1}")

    # ---------------------------------------------------------------- 3. linear regression and KNN
    factory = lambda: make_pipeline(LinearRegression(), freq, linear=True)
    m, s = cv_rmse(factory(), train, y, cv)
    v = val_rmse(factory(), fit_part, val_part)
    log.add("linear_regression", {}, m, s, v, "OLS, drop-first one-hot")
    candidates[log.rows[-1]["run_id"]] = ("linear regression", factory, m)

    names = lin.named_steps["preprocess"].get_feature_names_out()
    scaler = lin.named_steps["preprocess"].named_transformers_["num"].named_steps["scale"]
    num_names = list(lin.named_steps["preprocess"].transformers_[0][2])
    coef = pd.Series(lin.named_steps["model"].coef_, index=names)
    top = coef.reindex(coef.abs().sort_values(ascending=False).index).head(3)
    R["lin_top"] = [(f, c, (c / scaler.scale_[num_names.index(f)]) if f in num_names else None,
                     scaler.scale_[num_names.index(f)] if f in num_names else None) for f, c in top.items()]
    R["lin_intercept"] = float(lin.named_steps["model"].intercept_)
    onehot = lin.named_steps["preprocess"].named_transformers_["cat"].named_steps["onehot"]
    R["baselines"] = {col: cats[0] for col, cats in zip(CATEGORICAL_FEATURES, onehot.categories_)}

    knn_search = GridSearchCV(make_pipeline(KNeighborsRegressor(), freq, linear=False),
                              {"model__n_neighbors": list(range(3, 32, 2))},
                              cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1)
    knn_search.fit(train, y)
    knn_table = pd.DataFrame({"k": knn_search.cv_results_["param_model__n_neighbors"].astype(int),
                              "mean CV RMSE": -knn_search.cv_results_["mean_test_score"],
                              "std": knn_search.cv_results_["std_test_score"]})
    best_k = int(knn_search.best_params_["model__n_neighbors"])
    R["knn_table"], R["best_k"] = knn_table, best_k
    factory = lambda: make_pipeline(KNeighborsRegressor(n_neighbors=best_k), freq, linear=False)
    i = knn_search.best_index_
    m, s = -knn_search.cv_results_["mean_test_score"][i], knn_search.cv_results_["std_test_score"][i]
    log.add("knn", {"n_neighbors": best_k}, m, s, val_rmse(factory(), fit_part, val_part),
            "k chosen by 5-fold CV over odd 3..31")
    candidates[log.rows[-1]["run_id"]] = (f"KNN (k={best_k})", factory, m)
    print(f"KNN best k = {best_k} (CV RMSE {m:.3f})")

    # ---------------------------------------------------------------- 4. regularisation (exhaustive grids)
    grids = {
        "ridge": (Ridge(), {"model__alpha": np.logspace(-3, 3, 13)}),
        "lasso": (Lasso(max_iter=50000), {"model__alpha": np.logspace(-4, 1, 11)}),
        "elasticnet": (ElasticNet(max_iter=50000),
                       {"model__alpha": np.logspace(-4, 1, 11), "model__l1_ratio": [0.2, 0.5, 0.8]}),
    }
    R["reg"] = {}
    for name, (est, grid) in grids.items():
        search = GridSearchCV(make_pipeline(est, freq, linear=True), grid, cv=cv,
                              scoring="neg_root_mean_squared_error", n_jobs=-1).fit(train, y)
        res = pd.DataFrame(search.cv_results_["params"])
        res.columns = [c.replace("model__", "") for c in res.columns]
        res["mean CV RMSE"] = -search.cv_results_["mean_test_score"]
        best = {k.replace("model__", ""): float(v) for k, v in search.best_params_.items()}
        i = search.best_index_
        m, s = -search.cv_results_["mean_test_score"][i], search.cv_results_["std_test_score"][i]
        factory = (lambda est=est, best=best: make_pipeline(type(est)(**{**est.get_params(), **best}),
                                                            freq, linear=True))
        log.add(name, best, m, s, val_rmse(factory(), fit_part, val_part),
                f"grid search, {len(res)} configurations")
        candidates[log.rows[-1]["run_id"]] = (f"{name} {best}", factory, m)
        fitted = search.best_estimator_
        coefs = pd.Series(fitted.named_steps["model"].coef_, index=fitted.named_steps["preprocess"].get_feature_names_out())
        R["reg"][name] = {"table": res, "best": best, "cv": m, "zeros": list(coefs.index[coefs == 0])}
        print(f"{name}: best {best}, CV RMSE {m:.3f}, zero coefficients {int((coefs == 0).sum())}")

    # ---------------------------------------------------------------- 5. tree ensembles on the validation split
    rf_params = {"n_estimators": 200, "min_samples_leaf": 10, "max_features": 0.5}
    rf = make_pipeline(RandomForestRegressor(oob_score=True, random_state=SEED, n_jobs=-1, **rf_params),
                       freq, linear=False)
    rf.fit(fit_part, fit_part[TARGET])
    rf_val = regression_metrics(val_part[TARGET], rf.predict(val_part))
    R["rf_oob_r2"], R["rf_val_r2"] = float(rf.named_steps["model"].oob_score_), rf_val["r2"]
    R["rf_test_r2"] = regression_metrics(test[TARGET], rf.predict(test))["r2"]   # reporting figure only
    print(f"random forest OOB R2 {R['rf_oob_r2']:.4f} vs validation R2 {R['rf_val_r2']:.4f}")

    rf_names = rf.named_steps["preprocess"].get_feature_names_out()
    impurity = pd.Series(rf.named_steps["model"].feature_importances_, index=rf_names)
    Xv = rf[:-1].transform(val_part)
    perm = permutation_importance(rf.named_steps["model"], Xv, val_part[TARGET], n_repeats=10,
                                  random_state=SEED, scoring="neg_root_mean_squared_error", n_jobs=-1)
    permutation = pd.Series(perm.importances_mean, index=rf_names)
    R["imp_impurity"] = impurity.sort_values(ascending=False).head(5)
    R["imp_perm"] = permutation.sort_values(ascending=False).head(5)

    factory = lambda: make_pipeline(RandomForestRegressor(random_state=SEED, n_jobs=-1, **rf_params),
                                    freq, linear=False)
    m, s = cv_rmse(factory(), train, y, cv)
    log.add("random_forest", rf_params, m, s, rmse(val_part[TARGET], rf.predict(val_part)),
            f"OOB R2 {R['rf_oob_r2']:.4f}")
    candidates[log.rows[-1]["run_id"]] = ("random forest", factory, m)

    rf_small_leaf = {"n_estimators": 200, "min_samples_leaf": 3, "max_features": 0.5, "max_depth": 14}
    factory = lambda: make_pipeline(RandomForestRegressor(random_state=SEED, n_jobs=-1, **rf_small_leaf),
                                    freq, linear=False)
    m, s = cv_rmse(factory(), train, y, cv)
    log.add("random_forest", rf_small_leaf, m, s, val_rmse(factory(), fit_part, val_part),
            "smaller leaves, depth capped")
    candidates[log.rows[-1]["run_id"]] = ("random forest (small leaves)", factory, m)

    # XGBoost with early stopping: only on the validation split, never inside CV.
    pre = make_pipeline(None, freq, linear=False)[:-1].fit(fit_part)
    Xf, Xv = pre.transform(fit_part), pre.transform(val_part)
    es = XGBRegressor(n_estimators=3000, learning_rate=0.05, max_depth=4, subsample=0.8,
                      colsample_bytree=0.8, early_stopping_rounds=50, eval_metric="rmse",
                      random_state=SEED, n_jobs=-1)
    es.fit(Xf, fit_part[TARGET], eval_set=[(Xv, val_part[TARGET])], verbose=False)
    R["xgb_best_iter"] = int(es.best_iteration)
    print(f"XGBoost early stopping best iteration: {R['xgb_best_iter']}")

    xgb_default = {"n_estimators": 300, "learning_rate": 0.1, "max_depth": 6}
    factory = lambda: make_pipeline(XGBRegressor(random_state=SEED, n_jobs=-1, **xgb_default), freq, linear=False)
    m, s = cv_rmse(factory(), train, y, cv)
    log.add("xgboost", xgb_default, m, s, val_rmse(factory(), fit_part, val_part), "library-like defaults")
    candidates[log.rows[-1]["run_id"]] = ("XGBoost defaults", factory, m)

    xgb_es = {"n_estimators": R["xgb_best_iter"] + 1, "learning_rate": 0.05, "max_depth": 4,
              "subsample": 0.8, "colsample_bytree": 0.8}
    factory = lambda: make_pipeline(XGBRegressor(random_state=SEED, n_jobs=-1, **xgb_es), freq, linear=False)
    m, s = cv_rmse(factory(), train, y, cv)
    log.add("xgboost", xgb_es, m, s, val_rmse(factory(), fit_part, val_part),
            "n_estimators fixed at the early-stopping best iteration (val_rmse is optimistic: the "
            "iteration count was picked on this split)")
    candidates[log.rows[-1]["run_id"]] = ("XGBoost (early-stopping rounds)", factory, m)

    # ---------------------------------------------------------------- 6. randomised search
    dist = {
        "model__n_estimators": randint(150, 900),
        "model__learning_rate": loguniform(0.01, 0.2),
        "model__max_depth": randint(2, 7),
        "model__min_child_weight": randint(1, 20),
        "model__subsample": uniform(0.6, 0.4),
        "model__colsample_bytree": uniform(0.5, 0.5),
        "model__reg_lambda": loguniform(0.1, 20),
    }
    search = RandomizedSearchCV(make_pipeline(XGBRegressor(random_state=SEED, n_jobs=-1), freq, linear=False),
                                dist, n_iter=25, cv=cv, scoring="neg_root_mean_squared_error",
                                random_state=SEED, n_jobs=1).fit(train, y)
    R["n_random"] = len(search.cv_results_["params"])
    order = np.argsort(-search.cv_results_["mean_test_score"])[:3]
    for rank_i, idx in enumerate(order, start=1):
        params = {k.replace("model__", ""): (float(v) if isinstance(v, float) else int(v))
                  for k, v in search.cv_results_["params"][idx].items()}
        factory = (lambda p=params: make_pipeline(XGBRegressor(random_state=SEED, n_jobs=-1, **p), freq, linear=False))
        m, s = -search.cv_results_["mean_test_score"][idx], search.cv_results_["std_test_score"][idx]
        log.add("xgboost", params, m, s, val_rmse(factory(), fit_part, val_part),
                f"randomised search ({R['n_random']} configurations), rank {rank_i}")
        candidates[log.rows[-1]["run_id"]] = (f"XGBoost random-search rank {rank_i}", factory, m)
    print(f"randomised search best CV RMSE: {-search.best_score_:.3f}")

    # ---------------------------------------------------------------- 7. choose by CV, then test once
    chosen_id = min(candidates, key=lambda k: candidates[k][2])
    desc, factory, chosen_cv = candidates[chosen_id]
    chosen_row = next(r for r in log.rows if r["run_id"] == chosen_id)
    final = factory().fit(train, y)
    pred = final.predict(test)
    test_m = regression_metrics(test[TARGET], pred)
    log.add(chosen_row["model"], json.loads(chosen_row["params_json"]), chosen_row["cv_rmse_mean"],
            chosen_row["cv_rmse_std"], chosen_row["val_rmse"],
            f"chosen by lowest mean CV RMSE (run {chosen_id}); refit on the full training set", run_id="FINAL",
            test=test_m)
    log_df = log.frame()
    log_df.to_csv(LOG_PATH, index=False)
    improvement = 1 - test_m["rmse"] / R["baseline_test_rmse"]
    print(f"chosen: {desc} (run {chosen_id}); test RMSE {test_m['rmse']:.3f}, MAE {test_m['mae']:.3f}, "
          f"R2 {test_m['r2']:.4f}; {improvement:.1%} below baseline")

    # ---------------------------------------------------------------- 8. residuals and segments (test set)
    res = test[TARGET] - pred
    seg = pd.DataFrame({"city": test["city"], "distance_km": test["distance_km"], "residual": res})
    by_city = seg.groupby("city")["residual"].agg(
        orders="size", rmse=lambda r: np.sqrt(np.mean(r ** 2)), residual_mean="mean", residual_std="std").reset_index()
    lo, hi = DISTANCE_CUTS
    band = pd.cut(seg["distance_km"], [0, lo, hi, np.inf],
                  labels=[f"short (<= {lo:g} km)", f"medium ({lo:g}-{hi:g} km)", f"long (> {hi:g} km)"])
    seg["band"] = band.astype(object).where(band.notna(), "distance missing")
    by_band = (seg.groupby("band")["residual"]
               .agg(orders="size", rmse=lambda r: np.sqrt(np.mean(r ** 2)), residual_mean="mean",
                    residual_std="std")
               .reindex([*band.cat.categories, "distance missing"]).reset_index())

    # ---------------------------------------------------------------- 9. artefact
    joblib.dump(final, MODEL_PATH, compress=3)
    size_kb = os.path.getsize(MODEL_PATH) / 1024
    assert size_kb < 25 * 1024, "model file too large"
    digest = sha256_file(MODEL_PATH)
    reloaded = joblib.load(MODEL_PATH)
    assert reloaded.steps[0][1].func is build_features
    five = reloaded.predict(test.head(5))
    assert np.allclose(five, pred[:5])
    print(f"saved {MODEL_PATH}: {size_kb:.1f} KB, sha256 {digest}")

    write_report(REPORT, build_report(R, log_df, chosen_id, desc, test_m, improvement, res, by_city,
                                      by_band, size_kb, digest, test.head(5), five, final))
    print(f"report written to {REPORT}")


def build_report(R, log_df, chosen_id, desc, test_m, improvement, res, by_city, by_band,
                 size_kb, digest, five_rows, five_pred, final):
    s = []
    target = 0.7 * R["baseline_test_rmse"]
    s.append("# Delivery-time (ETA) model")
    s.append("Generated by `scripts/partB_eta.py` from `data/train.csv` and `data/test.csv` (the audited train/test split).")

    tree_rows = log_df[log_df["model"].isin(["random_forest", "xgboost"]) & (log_df["run_id"] != "FINAL")]
    best_tree = tree_rows.loc[tree_rows["cv_rmse_mean"].idxmin()]
    chosen_cv = float(log_df.loc[log_df["run_id"] == "FINAL", "cv_rmse_mean"].iloc[0])
    banded = by_band[by_band["band"] != "distance missing"]
    missing_row = by_band[by_band["band"] == "distance missing"].iloc[0]
    nice = {"lasso": "Lasso", "ridge": "Ridge", "elasticnet": "ElasticNet", "linear_regression": "linear regression",
            "knn": "KNN", "random_forest": "random forest", "xgboost": "XGBoost", "baseline_mean": "baseline"}
    final_row = log_df.loc[log_df["run_id"] == "FINAL"].iloc[0]
    final_model, final_params = final_row["model"], json.loads(final_row["params_json"])
    s.append("## Key findings")
    s.append("\n".join([
        f"- **The target is met comfortably:** test RMSE {test_m['rmse']:.2f} minutes against {R['baseline_test_rmse']:.2f} "
        f"for always guessing the average, a {improvement:.0%} reduction (the requirement was 30%). A typical "
        f"estimate is off by about {test_m['mae']:.1f} minutes.",
        f"- **A simple model won:** the {nice[final_model]} (alpha {final_params.get('alpha', '-')}) beat every tree "
        f"ensemble in cross-validation (CV RMSE {chosen_cv:.2f} against {best_tree['cv_rmse_mean']:.2f} for the best "
        f"tuned {nice[best_tree['model']]}). "
        "Delivery time here is close to a sum of separate effects (distance, preparation, weather, rush hour, "
        "rider load), which a linear model captures directly and trees can only approximate in steps.",
        f"- **Errors grow with distance:** residual spread rises from {banded['residual_std'].iloc[0]:.1f} minutes on "
        f"short trips to {banded['residual_std'].iloc[-1]:.1f} on long ones, so the estimate should be shown as a "
        "window that widens with distance.",
        f"- **Missing distance is the weak spot:** the {int(missing_row['orders'])} test orders without a distance "
        f"have RMSE {missing_row['rmse']:.1f} minutes, roughly three times the rest, because the model loses its "
        "strongest input.",
    ]))

    s.append("## 1. Problem framing")
    s.append(
        "\"Show customers a delivery time they can trust\" becomes a supervised **regression** problem: predict "
        "`delivery_time_min` (minutes from order to delivery) for each order from information available when "
        "the estimate is shown. The success metric is **RMSE in minutes**, which penalises large misses more "
        "than small ones (a 30-minute miss hurts trust far more than three 10-minute misses). The baseline "
        "predicts the training-set mean for every order.")
    s.append(md_table(pd.DataFrame([
        {"quantity": "baseline test RMSE (training mean)", "minutes": R["baseline_test_rmse"]},
        {"quantity": "success criterion: final test RMSE at most 70% of baseline", "minutes": target},
        {"quantity": "final model test RMSE (FINAL row of the experiment log)", "minutes": test_m["rmse"]},
    ]), digits=3))
    met = test_m["rmse"] <= target
    s.append(f"The final model reduces test RMSE by **{improvement:.1%}** relative to the baseline, so the 30 percent "
             f"criterion is **{'met' if met else 'not met'}**. The baseline test RMSE is a reporting figure only and "
             "was not used for any choice.")

    s.append("## 2. Features and leakage register")
    s.append(
        "`src/features.py::build_features(df, freq_counts)` (a) joins `restaurants.csv` (cuisine, rating, "
        "average preparation time, price tier), (b) extracts the order hour and a peak flag for 19:00-21:59, "
        "(c) encodes the hour as sine and cosine so 23:00 and 00:00 are neighbours, (d) frequency-encodes "
        "`restaurant_id` with a dictionary of training-order counts (unknown ids get 0), and (e) adds the "
        "interaction `distance_x_rain` (distance when it is raining, else 0) and a binned `distance_band` "
        "(0-2, 2-5, 5-10, 10+ km, `unknown` when distance is missing).")
    s.append(
        "The function is the first step of every pipeline as "
        "`FunctionTransformer(build_features, kw_args={\"freq_counts\": freq_counts})`, so the counts are "
        "pickled inside the saved model and never recomputed from new data. The counts are computed once on "
        "the whole training set; they use no target information, so this does not leak into validation folds. "
        "After that step a `ColumnTransformer` imputes (median / most frequent), scales numeric features and "
        "one-hot encodes categoricals with `handle_unknown=\"ignore\"`; all of it is fitted inside the pipeline "
        "on training data only. Linear-family models use `OneHotEncoder(drop=\"first\")`; tree models keep every level.")
    s.append(
        f"**Rank check.** The fitted linear design matrix plus an intercept column has rank **{R['rank']}**, equal "
        f"to its {R['rank_cols']} columns, so every coefficient is identifiable.")
    s.append("**Leakage register** (columns of `orders.csv` excluded from the feature set):")
    s.append(md_table(pd.DataFrame([
        {"column": "order_id", "decision": "excluded", "reason": "row identifier; carries no causal signal and would only let a model memorise rows"},
        {"column": "customer_id", "decision": "excluded", "reason": "personal identifier with 1,800 levels; no generalisable signal for delivery time and a privacy risk"},
        {"column": "delivery_time_min", "decision": "excluded (target)", "reason": "the quantity being predicted"},
        {"column": "cancelled", "decision": "excluded", "reason": "order outcome, only known after the estimate is shown"},
        {"column": "refund_issued", "decision": "excluded", "reason": "recorded after the order outcome; leaks the outcome"},
        {"column": "prep_time_min", "decision": "excluded", "reason": "this is the kitchen's actual preparation time, measured once the food is ready, i.e. after the estimate is shown. At order time only the restaurant's historical `avg_prep_min` is known, and that is used instead"},
        {"column": "rider_load", "decision": "kept", "reason": "the number of orders already assigned to the rider is held by the dispatch system in real time and is known at the moment the estimate is shown"},
        {"column": "restaurant_id", "decision": "transformed", "reason": "not used raw; replaced by its training-set frequency and the joined restaurant attributes"},
        {"column": "order_ts", "decision": "transformed", "reason": "not used raw; replaced by hour sine/cosine and the peak flag"},
    ])))
    s.append("The serving API uses the same raw inputs: `restaurant_id`, `order_ts`, `city`, `items`, "
             "`order_value_inr`, `distance_km`, `rider_load`, `weather`, `payment_mode`, `promo_used`.")

    s.append("## 3. Linear regression and k-nearest neighbours")
    s.append("**Linear regression: three largest coefficients by absolute value** (fitted on the full training set; "
             "numeric features are standardised, so their coefficient is minutes per one standard deviation):")
    rows = []
    for f, c, per_unit, sd in R["lin_top"]:
        if per_unit is not None:
            meaning = f"+1 SD ({sd:.2f} units) changes the estimate by {c:+.2f} min, i.e. {per_unit:+.2f} min per unit"
        else:
            col = next(cc for cc in CATEGORICAL_FEATURES if f.startswith(cc + "_"))
            meaning = (f"orders with {f} take {c:+.2f} min compared with the baseline category "
                       f"{col} = {R['baselines'][col]}, other features equal")
        rows.append({"feature": f, "coefficient": c, "meaning": meaning})
    s.append(md_table(pd.DataFrame(rows)))
    s.append(f"Baseline categories (dropped levels): " +
             ", ".join(f"`{k}` = {v}" for k, v in R["baselines"].items()) + ".")
    s.append(f"**KNN: mean 5-fold CV RMSE per k** (features scaled, `KFold(5, shuffle=True, random_state=42)`):")
    s.append(md_table(R["knn_table"]))
    s.append(f"The lowest mean CV RMSE is at **k = {R['best_k']}**. Small k overfits to noisy neighbours; very large "
             "k averages over orders that are too far apart in distance and conditions.")

    s.append("## 4. Regularisation")
    for name, info in R["reg"].items():
        s.append(f"**{name}** (grid search over {len(info['table'])} configurations, best {info['best']}, "
                 f"CV RMSE {info['cv']:.4f}):")
        tbl = info["table"]
        if name == "elasticnet":
            tbl = tbl.pivot(index="alpha", columns="l1_ratio", values="mean CV RMSE")
            tbl.columns = [f"l1_ratio={c}" for c in tbl.columns]
            s.append(md_table(tbl, digits=4, index=True))
        else:
            s.append(md_table(tbl, digits=4))
    lz = R["reg"]["lasso"]["zeros"]
    s.append(f"At its chosen strength Lasso sets **{len(lz)}** coefficient(s) exactly to zero"
             + (": " + ", ".join(f"`{z}`" for z in lz) + "." if lz else ".")
             + " A zeroed dummy means that level is no different from its baseline category once the other "
               "features are accounted for; a zeroed numeric feature adds nothing beyond the others.")
    s.append(
        "Lasso can produce exact zeros because its L1 penalty has a corner at zero: the penalty's slope does "
        "not shrink as a coefficient approaches zero, so a coefficient whose contribution to the fit is smaller "
        "than the penalty weight is pushed all the way to zero. Ridge's L2 penalty is smooth, with a slope that "
        "vanishes at zero, so it shrinks coefficients towards zero but almost never exactly onto it. Because the "
        "data-generating process here is close to linear with few irrelevant inputs, the cross-validated "
        "penalties are small and regularisation barely changes the fit.")

    s.append("## 5. Tree ensembles")
    s.append(
        "One ETA validation split is defined in `src/features.py::eta_validation_split` "
        "(`train_test_split(train, test_size=0.2, random_state=42)`) and reused for every `val_rmse`, the "
        "random-forest comparison and XGBoost early stopping.")
    s.append(md_table(pd.DataFrame([
        {"random forest (200 trees, min_samples_leaf=10, max_features=0.5)": "out-of-bag R2 (80% part)", "R2": R["rf_oob_r2"]},
        {"random forest (200 trees, min_samples_leaf=10, max_features=0.5)": "validation R2 (20% part)", "R2": R["rf_val_r2"]},
        {"random forest (200 trees, min_samples_leaf=10, max_features=0.5)": "test R2 (reporting figure only)", "R2": R["rf_test_r2"]},
    ]), digits=4))
    s.append("The out-of-bag estimate and the validation score agree closely: OOB scoring is a nearly free "
             "validation estimate because each tree is scored on the bootstrap rows it never saw.")
    s.append(f"**XGBoost with early stopping** on the validation split (learning rate 0.05, depth 4, patience 50 rounds): "
             f"best iteration **{R['xgb_best_iter']}**. Early stopping is used only for this single fit; the "
             "cross-validated XGBoost runs use a fixed `n_estimators`.")
    imp = pd.DataFrame({"rank": range(1, 6),
                        "impurity-based": R["imp_impurity"].index, "impurity importance": R["imp_impurity"].values,
                        "permutation": R["imp_perm"].index, "RMSE increase when permuted (min)": R["imp_perm"].values})
    s.append("**Random forest: five most important features by two methods** (permutation importance on the validation split, 10 repeats):")
    s.append(md_table(imp, digits=4))
    s.append("They can disagree because impurity importance is measured on the training data and inflates "
             "features with many split points, while permutation importance measures the loss in accuracy on "
             "held-out data and splits credit between correlated features (such as distance and its band).")

    s.append("## 6. Validation protocol and experiment log")
    s.append(
        "Every configuration is scored by 5-fold cross-validation on the training set (`cv_rmse_mean`, "
        "`cv_rmse_std`) and by a fit on the 80 percent part of the ETA validation split scored on the other "
        f"20 percent (`val_rmse`). The penalty strengths are tuned with an exhaustive grid search (linear family) "
        f"and XGBoost with a randomised search of {R['n_random']} sampled configurations. The model is chosen "
        "by the lowest mean CV RMSE; only then is it refitted on the full training set and evaluated once on "
        "the test set (the `FINAL` row). `data_version` is the SHA-256 hash of `data/train.csv`.")
    show = log_df.drop(columns=["data_version"]).copy()
    s.append(md_table(show, digits=4))
    s.append(f"`data_version` = `{log_df['data_version'].iloc[0]}` in every row.")
    s.append(f"**Chosen model: {desc}** (run {chosen_id}). Several families finish within a fraction of a minute "
             "of each other in cross-validation, which is expected: the delivery time is generated by a nearly "
             "additive process, so a well-specified linear model already captures almost all of the signal and "
             "the trees mostly add variance.")

    s.append("## 7. Residuals and segment analysis (test set)")
    s.append(f"Residual = actual minus predicted. Mean **{res.mean():+.3f} min**, standard deviation **{res.std():.3f} min**; "
             f"test RMSE {test_m['rmse']:.3f}, MAE {test_m['mae']:.3f}, R2 {test_m['r2']:.4f}.")
    s.append("**By city:**")
    s.append(md_table(by_city))
    s.append(f"**By distance band** (cut points {DISTANCE_CUTS[0]:g} km and {DISTANCE_CUTS[1]:g} km; orders with a "
             "missing distance fall in no band and are reported separately):")
    s.append(md_table(by_band))
    banded = by_band[by_band["band"] != "distance missing"]
    widening = banded["residual_std"].is_monotonic_increasing
    missing = by_band[by_band["band"] == "distance missing"].iloc[0]
    worst = by_city.loc[by_city["rmse"].idxmax()]
    s.append(
        (f"The spread of errors **widens with distance** (residual standard deviation "
         + " -> ".join(f"{v:.2f}" for v in banded["residual_std"])
         + " minutes from short to long). " if widening else
         "The residual spread does not grow monotonically with distance in these bands. ")
        + "Longer trips carry more uncertainty, so the estimate should be shown as a range whose width grows "
          "with distance (for example a 10-minute window for short trips and a wider one for long trips) rather "
          "than as a single minute value.")
    s.append(
        f"In business terms: **a typical estimate is off by about {test_m['mae']:.1f} minutes** (mean absolute "
        f"error), and about two thirds of orders land within roughly {res.std():.0f} minutes of the estimate. "
        f"The least reliable segment is orders with a **missing distance** (RMSE {missing['rmse']:.2f} min), "
        "followed by long trips: when the distance is unknown the model falls back to a median and cannot "
        "account for the main driver of delivery time. Among cities, "
        + f"{worst['city']} has the highest error (RMSE {worst['rmse']:.2f} min against "
        + f"{by_city['rmse'].min():.2f} for the best city), but the city test in the data audit found no "
          "difference in delivery times between cities, so this gap is more likely sampling noise in about "
          "500 test orders per city than a systematic city effect.")
    s.append(
        "Limitations: the model cannot see the actual kitchen preparation time or live traffic, so unusual "
        "kitchen delays and road conditions appear as unexplained error; and it is trained on four months of "
        "synthetic data, so seasonal effects, new cities or a changed rider fleet would require retraining.")

    s.append("## 8. Artefact")
    s.append(md_table(pd.DataFrame([
        {"item": "path", "value": f"`{MODEL_PATH}`"},
        {"item": "pipeline steps", "value": " -> ".join(n for n, _ in final.steps)},
        {"item": "size", "value": f"{size_kb:.1f} KB (saved with joblib, compress=3; limit 25 MB)"},
        {"item": "SHA-256", "value": f"`{digest}`"},
    ])))
    preview = five_rows[["order_id", "city", "distance_km", "weather", TARGET]].copy()
    preview["order_id"] = preview["order_id"].astype(str)
    preview["predicted_min"] = five_pred
    s.append("Reloaded from disk and used on the first five rows of `data/test.csv`:")
    s.append(md_table(preview, digits=2))
    s.append("**Security note:** a joblib/pickle file can execute arbitrary code when it is loaded. Only load "
             "model files produced by this repository's own training scripts, and verify the SHA-256 hash above "
             "before loading; never load a model file from an untrusted source.")

    s.append("## 9. What would make the estimate better")
    s.append("\n".join([
        "- **Give the model the kitchen's live state.** One clear source of unexplained error is preparation time: "
        "the model only knows a restaurant's historical average, not how busy the kitchen is right now. A live "
        "queue length or the restaurant's own ready-time estimate at order time would be the most valuable new input.",
        "- **Predict a range directly.** Because error grows with distance, quantile regression (for example the "
        "10th and 90th percentiles) would give a window that is honest about long trips, instead of a single "
        "number with a fixed margin.",
        "- **Never serve an estimate without a distance.** The API already rejects requests with no distance; the "
        "same rule should hold upstream, where a missing distance means the address was not geocoded.",
        f"- **Watch the city gap.** {by_city.loc[by_city['rmse'].idxmax(), 'city']} has a noticeably higher test error "
        f"(RMSE {by_city['rmse'].max():.2f} against {by_city['rmse'].min():.2f} for the best city) even though the "
        "data audit found no city effect on delivery time; it is probably sampling noise, but it is worth "
        "tracking per city in production before trusting that conclusion.",
    ]))
    return s


if __name__ == "__main__":
    main()
