"""CLI: train on the full history and forecast a product's sales for a future period."""

import argparse

from sales_forecasting.data.loader import load_raw_sales
from sales_forecasting.features import TARGET_COLUMN, build_features, get_feature_columns
from sales_forecasting.forecast import forecast_product
from sales_forecasting.models import XGBoostModel
from sales_forecasting.visualize import plot_forecast


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--product-id", type=int, default=1)
    parser.add_argument("--periods", type=int, default=30, help="Number of future days to forecast")
    parser.add_argument("--plot", type=str, default=None, help="Optional path to save a forecast chart to")
    args = parser.parse_args()

    raw = load_raw_sales()
    features = build_features(raw)

    model = XGBoostModel()
    model.fit(features[get_feature_columns()], features[TARGET_COLUMN])

    forecast = forecast_product(model, raw, args.product_id, args.periods)
    print(forecast.to_string(index=False))

    if args.plot:
        fig = plot_forecast(raw, forecast, args.product_id)
        fig.savefig(args.plot)
        print(f"Saved chart to {args.plot}")


if __name__ == "__main__":
    main()
