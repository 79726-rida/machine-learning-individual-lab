"""Generate multi-day-ahead forecasts for a single product.

Forecasting future dates requires lag/rolling features that depend on sales we have not
observed yet, so this predicts one day at a time and feeds each prediction back in as
history before computing the next day's features (a standard recursive forecasting setup).
"""

import numpy as np
import pandas as pd

from sales_forecasting.features import TARGET_COLUMN, build_features, get_feature_columns

RAW_COLUMNS = ["date", "product_id", "units_sold", "price", "on_promotion"]


def forecast_product(model, history: pd.DataFrame, product_id: int, periods: int) -> pd.DataFrame:
    """Forecast ``periods`` future days for ``product_id`` using ``model``.

    ``history`` is the raw (unfeaturized) sales dataframe, as returned by
    :func:`sales_forecasting.data.loader.load_raw_sales`, covering at least the product's
    full history. ``model`` must already be trained (expose ``predict``) on the feature
    columns from :func:`sales_forecasting.features.get_feature_columns`.
    """

    product_history = (
        history.loc[history["product_id"] == product_id, RAW_COLUMNS]
        .sort_values("date")
        .reset_index(drop=True)
    )
    last_row = product_history.iloc[-1]
    future_dates = pd.date_range(last_row["date"] + pd.Timedelta(days=1), periods=periods, freq="D")

    feature_cols = get_feature_columns()
    extended = product_history.copy()
    extended[TARGET_COLUMN] = extended[TARGET_COLUMN].astype(float)
    forecasts = []

    for date in future_dates:
        extended = pd.concat(
            [
                extended,
                pd.DataFrame(
                    [
                        {
                            "date": date,
                            "product_id": product_id,
                            "units_sold": np.nan,
                            "price": last_row["price"],
                            "on_promotion": False,
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )

        features_today = build_features(extended).iloc[[-1]]
        predicted = max(0.0, float(model.predict(features_today[feature_cols])[0]))

        extended.loc[extended.index[-1], TARGET_COLUMN] = predicted
        forecasts.append({"date": date, "product_id": product_id, "predicted_units_sold": predicted})

    return pd.DataFrame(forecasts)
