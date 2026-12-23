"""Train the baseline and scikit-learn models and print a quick sanity-check MAE.

This is a smoke test for the models, not the full evaluation (see later: model comparison).
"""

import pandas as pd
from sklearn.metrics import mean_absolute_error

from sales_forecasting.config import PROCESSED_FEATURES_FILE
from sales_forecasting.features import TARGET_COLUMN, get_feature_columns, split_train_test
from sales_forecasting.models import NaiveLagBaseline, RandomForestModel, XGBoostModel


def main() -> None:
    df = pd.read_csv(PROCESSED_FEATURES_FILE, parse_dates=["date"])
    train, test = split_train_test(df)

    feature_cols = get_feature_columns()
    X_train, y_train = train[feature_cols], train[TARGET_COLUMN]
    X_test, y_test = test[feature_cols], test[TARGET_COLUMN]

    models = [
        ("Naive (lag_7)", NaiveLagBaseline()),
        ("Random Forest", RandomForestModel()),
        ("XGBoost", XGBoostModel()),
    ]
    for name, model in models:
        model.fit(X_train, y_train)
        mae = mean_absolute_error(y_test, model.predict(X_test))
        print(f"{name}: MAE = {mae:.2f}")


if __name__ == "__main__":
    main()
