"""Build the processed, feature-engineered dataset from the raw sales data."""

from sales_forecasting.config import PROCESSED_DATA_DIR, PROCESSED_FEATURES_FILE
from sales_forecasting.data.loader import load_raw_sales
from sales_forecasting.features import build_features


def main() -> None:
    raw = load_raw_sales()
    features = build_features(raw)

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    features.to_csv(PROCESSED_FEATURES_FILE, index=False)
    print(f"Wrote {len(features):,} feature rows to {PROCESSED_FEATURES_FILE}")


if __name__ == "__main__":
    main()
