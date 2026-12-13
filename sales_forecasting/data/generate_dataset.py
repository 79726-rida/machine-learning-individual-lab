"""Generate a synthetic historical sales dataset.

No real-world sales dataset was supplied with the project proposal, so this module produces
a realistic stand-in: daily unit sales per product with a trend, weekly and yearly
seasonality, occasional promotions, and noise. The output schema (date, product_id,
units_sold, price, on_promotion) is what the rest of the pipeline is built against, so a real
dataset can later be substituted as long as it matches these columns.
"""

import numpy as np
import pandas as pd

from sales_forecasting.config import (
    HISTORY_END_DATE,
    HISTORY_START_DATE,
    N_PRODUCTS,
    RANDOM_SEED,
    RAW_DATA_DIR,
    RAW_SALES_FILE,
)


def _simulate_product(product_id: int, dates: pd.DatetimeIndex, rng: np.random.Generator) -> pd.DataFrame:
    n = len(dates)
    day_index = np.arange(n)

    base_demand = rng.uniform(20, 200)
    trend_per_day = rng.uniform(-0.01, 0.05)
    yearly_amplitude = base_demand * rng.uniform(0.1, 0.4)
    weekly_amplitude = base_demand * rng.uniform(0.05, 0.2)
    noise_scale = base_demand * 0.1

    yearly_seasonality = yearly_amplitude * np.sin(2 * np.pi * day_index / 365.25)
    weekly_seasonality = weekly_amplitude * np.sin(2 * np.pi * dates.dayofweek.to_numpy() / 7)
    trend = trend_per_day * day_index
    noise = rng.normal(0, noise_scale, size=n)

    on_promotion = rng.random(n) < 0.08
    promotion_boost = np.where(on_promotion, base_demand * rng.uniform(0.3, 0.8), 0.0)

    units_sold = base_demand + trend + yearly_seasonality + weekly_seasonality + promotion_boost + noise
    units_sold = np.clip(np.round(units_sold), 0, None).astype(int)

    price = rng.uniform(5, 100)
    prices = np.where(on_promotion, price * rng.uniform(0.7, 0.9), price)

    return pd.DataFrame(
        {
            "date": dates,
            "product_id": product_id,
            "units_sold": units_sold,
            "price": np.round(prices, 2),
            "on_promotion": on_promotion,
        }
    )


def generate_sales_dataset(
    n_products: int = N_PRODUCTS,
    start_date: str = HISTORY_START_DATE,
    end_date: str = HISTORY_END_DATE,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Build a synthetic daily sales history for ``n_products`` products."""

    dates = pd.date_range(start=start_date, end=end_date, freq="D")
    rng = np.random.default_rng(seed)

    frames = [_simulate_product(product_id, dates, rng) for product_id in range(1, n_products + 1)]
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = generate_sales_dataset()
    df.to_csv(RAW_SALES_FILE, index=False)
    print(f"Wrote {len(df):,} rows for {df['product_id'].nunique()} products to {RAW_SALES_FILE}")


if __name__ == "__main__":
    main()
