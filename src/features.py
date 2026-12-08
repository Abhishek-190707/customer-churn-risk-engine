"""Model-side feature engineering and score calibration.

Kept in its own lightweight module so that loading the saved pipeline (app.py,
evaluate.py) does not import the training code or the XGBoost/LightGBM stack.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression


class DomainFeatureEngineer(BaseEstimator, TransformerMixin):
    """Creates behavioral interaction features inside the sklearn Pipeline.

    Every derived column is a function of point-in-time features only, so it is
    as leak-free as the SQL inputs.
    """

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X["active_span_days"] = (X["tenure_days"] - X["recency_days"]).clip(lower=0)
        X["is_repeat_buyer"] = (X["total_orders"] > 1).astype(int)
        X["spend_per_item"] = X["total_spend"] / X["avg_items_per_order"].replace(0, 1)
        X["orders_per_active_month"] = X["total_orders"] / np.maximum(X["tenure_days"] / 30.0, 1.0)
        return X


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_platt_calibrator(raw_scores: np.ndarray, y_true: np.ndarray) -> LogisticRegression:
    """Fits Platt scaling (a logistic regression on the logit of the raw score).

    Class-weighted models push scores toward 50%; this maps them back to real churn
    probabilities while keeping the customer ranking unchanged (monotone mapping).
    """
    calibrator = LogisticRegression(C=1e6, max_iter=1000)
    calibrator.fit(_logit(raw_scores), y_true)
    return calibrator


def apply_calibrator(calibrator: LogisticRegression, raw_scores: np.ndarray) -> np.ndarray:
    """Returns calibrated churn probabilities for raw model scores."""
    return calibrator.predict_proba(_logit(raw_scores))[:, 1]
