"""Shared paths and settings for the sales forecasting system."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
RAW_SALES_FILE = RAW_DATA_DIR / "sales_data.csv"
PROCESSED_FEATURES_FILE = PROCESSED_DATA_DIR / "features.csv"

RANDOM_SEED = 42

# Synthetic dataset generation settings
N_PRODUCTS = 10
HISTORY_START_DATE = "2021-01-01"
HISTORY_END_DATE = "2024-12-31"

# Feature engineering settings
LAG_DAYS = (1, 7, 14, 28)
ROLLING_WINDOWS = (7, 28)

# Train/test split: number of most recent days per product held out for evaluation
TEST_DAYS = 90
