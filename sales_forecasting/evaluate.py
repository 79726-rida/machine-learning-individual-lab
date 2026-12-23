"""Evaluate and compare the forecasting models on the held-out test set."""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from sales_forecasting.config import PROCESSED_FEATURES_FILE
from sales_forecasting.features import TARGET_COLUMN, get_feature_columns, split_train_test
from sales_forecasting.models import NaiveLagBaseline, RandomForestModel, XGBoostModel


def _mape(y_true, y_pred) -> float:
    # Rows with zero actual sales would divide by zero and are rare/uninformative, so skip them.
    mask = y_true != 0
    return float((np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])).mean() * 100)


def evaluate_model(model, X_train, y_train, X_test, y_test) -> dict:
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    return {
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": mean_squared_error(y_test, predictions) ** 0.5,
        "MAPE (%)": _mape(y_test.to_numpy(), predictions),
        "R2": r2_score(y_test, predictions),
    }


def compare_models() -> pd.DataFrame:
    df = pd.read_csv(PROCESSED_FEATURES_FILE, parse_dates=["date"])
    train, test = split_train_test(df)

    feature_cols = get_feature_columns()
    X_train, y_train = train[feature_cols], train[TARGET_COLUMN]
    X_test, y_test = test[feature_cols], test[TARGET_COLUMN]

    models = {
        "Naive (lag_7)": NaiveLagBaseline(),
        "Random Forest": RandomForestModel(),
        "XGBoost": XGBoostModel(),
    }
    results = {
        name: evaluate_model(model, X_train, y_train, X_test, y_test)
        for name, model in models.items()
    }
    return pd.DataFrame(results).T


def main() -> None:
    results = compare_models()
    print(results.round(2).to_string())
    best = results["MAE"].idxmin()
    print(f"\nBest model by MAE: {best}")


if __name__ == "__main__":
    main()
