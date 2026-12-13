# Sales Forecasting System

Machine learning-based system for forecasting product-level sales from historical sales data.

Based on the individual project proposal "Designing and Implementation of a Machine
Learning-Based Sales Forecasting System".

## Project layout

```
sales_forecasting/
  config.py            # shared paths and settings
  data/
    generate_dataset.py # synthetic historical sales dataset generator
```

## Setup

```bash
pip install -r requirements.txt
python -m sales_forecasting.data.generate_dataset
```

This writes a synthetic historical sales dataset to `data/raw/sales_data.csv`, used as the
starting point for the data preparation, modeling, and evaluation steps added in later commits.
