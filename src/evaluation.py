"""Shared evaluation helpers for the regression models."""
import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_validate

SEED = 42


def kfold(n_splits=5):
    return KFold(n_splits=n_splits, shuffle=True, random_state=SEED)


def cv_rmse(estimator, X, y, cv=None):
    """Mean and standard deviation of 5-fold cross-validated RMSE."""
    scores = cross_validate(estimator, X, y, cv=cv or kfold(),
                            scoring="neg_root_mean_squared_error", n_jobs=1)
    rmse = -scores["test_score"]
    return float(rmse.mean()), float(rmse.std())


def regression_metrics(y_true, y_pred):
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))
