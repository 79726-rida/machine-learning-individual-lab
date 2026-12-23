"""Forecasting models: a naive baseline and a scikit-learn regressor.

Both expose the same fit/predict interface so later code (forecast generation,
evaluation) can treat any model the same way.
"""

from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from sales_forecasting.config import RANDOM_SEED


class NaiveLagBaseline:
    """Predicts next-day sales as last week's sales for the same product (lag_7).

    Exists as a sanity-check floor: any trained model should beat this to be worth using.
    """

    def fit(self, X, y):
        return self

    def predict(self, X):
        return X["lag_7"].to_numpy()


class RandomForestModel:
    """scikit-learn RandomForestRegressor wrapped to the common fit/predict interface."""

    def __init__(self, **kwargs):
        kwargs.setdefault("n_estimators", 200)
        kwargs.setdefault("random_state", RANDOM_SEED)
        self.model = RandomForestRegressor(**kwargs)

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)


class XGBoostModel:
    """XGBRegressor wrapped to the common fit/predict interface."""

    def __init__(self, **kwargs):
        kwargs.setdefault("n_estimators", 300)
        kwargs.setdefault("learning_rate", 0.05)
        kwargs.setdefault("random_state", RANDOM_SEED)
        self.model = XGBRegressor(**kwargs)

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)
