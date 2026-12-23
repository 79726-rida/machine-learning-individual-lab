"""Plot a product's historical sales alongside its forecast."""

import matplotlib.pyplot as plt
import pandas as pd


def plot_forecast(
    history: pd.DataFrame, forecast: pd.DataFrame, product_id: int, history_days: int = 180
) -> plt.Figure:
    """Line chart of recent historical units_sold plus the forecasted period.

    Only the most recent ``history_days`` of history are shown so the forecast,
    which is usually much shorter, stays visible rather than compressed flat.
    """

    recent_history = (
        history[history["product_id"] == product_id].sort_values("date").tail(history_days)
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(recent_history["date"], recent_history["units_sold"], label="Historical sales")
    ax.plot(
        forecast["date"],
        forecast["predicted_units_sold"],
        label="Forecast",
        linestyle="--",
        color="darkorange",
    )
    ax.set_title(f"Product {product_id}: historical sales vs. forecast")
    ax.set_xlabel("Date")
    ax.set_ylabel("Units sold")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig
