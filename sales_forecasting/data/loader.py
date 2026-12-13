"""Loading of the raw historical sales dataset."""

import pandas as pd

from sales_forecasting.config import RAW_SALES_FILE


def load_raw_sales(path=RAW_SALES_FILE) -> pd.DataFrame:
    """Load the raw sales CSV, sorted by product and date."""

    df = pd.read_csv(path, parse_dates=["date"])
    df["on_promotion"] = df["on_promotion"].astype(bool)
    return df.sort_values(["product_id", "date"]).reset_index(drop=True)
