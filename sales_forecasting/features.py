"""Feature engineering for the sales forecasting models.

Turns the raw daily (date, product_id, units_sold, price, on_promotion) records into a
model-ready table: calendar features that capture weekly/yearly seasonality, lag features
and rolling statistics that capture recent demand, both computed per product so one
product's history never leaks into another's.
"""

import pandas as pd

from sales_forecasting.config import LAG_DAYS, ROLLING_WINDOWS, TEST_DAYS

TARGET_COLUMN = "units_sold"


def _add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    df["day_of_week"] = df["date"].dt.dayofweek
    df["day_of_month"] = df["date"].dt.day
    df["month"] = df["date"].dt.month
    df["day_of_year"] = df["date"].dt.dayofyear
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
    return df


def _add_lag_and_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    grouped_target = df.groupby("product_id")[TARGET_COLUMN]

    for lag in LAG_DAYS:
        df[f"lag_{lag}"] = grouped_target.shift(lag)

    for window in ROLLING_WINDOWS:
        shifted = grouped_target.shift(1)
        df[f"rolling_mean_{window}"] = shifted.groupby(df["product_id"]).transform(
            lambda s: s.rolling(window, min_periods=1).mean()
        )
        df[f"rolling_std_{window}"] = shifted.groupby(df["product_id"]).transform(
            lambda s: s.rolling(window, min_periods=1).std()
        )

    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar, lag, and rolling features to a raw sales dataframe.

    Rows at the start of each product's history that lack enough prior observations for the
    longest lag/window are dropped, since they would otherwise need to be imputed rather than
    reflect real historical demand.
    """

    df = df.sort_values(["product_id", "date"]).reset_index(drop=True).copy()
    df = _add_calendar_features(df)
    df = _add_lag_and_rolling_features(df)
    df["on_promotion"] = df["on_promotion"].astype(int)

    feature_cols = get_feature_columns()
    return df.dropna(subset=feature_cols).reset_index(drop=True)


def get_feature_columns() -> list[str]:
    """Names of the model input columns produced by :func:`build_features`."""

    lag_cols = [f"lag_{lag}" for lag in LAG_DAYS]
    rolling_cols = [
        f"rolling_{stat}_{window}" for window in ROLLING_WINDOWS for stat in ("mean", "std")
    ]
    calendar_cols = ["day_of_week", "day_of_month", "month", "day_of_year", "is_weekend"]
    return calendar_cols + lag_cols + rolling_cols + ["on_promotion", "price"]


def split_train_test(
    df: pd.DataFrame, test_days: int = TEST_DAYS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Time-based train/test split: the last ``test_days`` days per product become the test set.

    A random split would let the model train on days that come after some of its test days,
    which a real forecaster would never have access to, so the split must be chronological.
    """

    cutoff = df["date"].max() - pd.Timedelta(days=test_days)
    train = df[df["date"] <= cutoff].reset_index(drop=True)
    test = df[df["date"] > cutoff].reset_index(drop=True)
    return train, test
