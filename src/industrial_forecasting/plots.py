"""Visualize an explicitly labeled synthetic holdout window."""

from datetime import timedelta

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

COLORS = {
    "Observed": "#182b39",
    "Persistence": "#a55419",
    "Ridge": "#365caa",
    "LightGBM": "#007b73",
    "LSTM ensemble": "#80478e",
}
LINESTYLES = {
    "Observed": "-",
    "Persistence": "--",
    "Ridge": "-.",
    "LightGBM": ":",
    "LSTM ensemble": "--",
}


def plot_forecasts(predictions: pd.DataFrame):
    """Plot a fixed holdout day against target end times at the 30-minute lead."""
    sample = predictions[
        (predictions["split"] == "holdout") & (predictions["horizon_minutes"] == 30)
    ]
    day = sample["target_end"].min().normalize() + timedelta(days=2)
    grid = pd.date_range(day, periods=96, freq="15min")
    observed = sample.drop_duplicates("target_end").set_index("target_end")["actual_kw"]
    forecasts = sample.pivot(index="target_end", columns="model", values="forecast_kw")
    panel = forecasts.assign(Observed=observed).reindex(grid)

    fig, ax = plt.subplots(figsize=(10, 4.1), layout="constrained")
    fig.set_facecolor("#f5f7f8")
    ax.set_facecolor("#ffffff")
    for name, color in COLORS.items():
        if name in panel:
            observed_line = name == "Observed"
            ax.plot(
                panel.index,
                panel[name],
                label=name,
                color=color,
                linewidth=2.2 if observed_line else 1.35,
                linestyle=LINESTYLES[name],
                zorder=4 if observed_line else 3,
            )
    ax.set_title("Synthetic factory load | 30-minute forecasts", loc="left", weight="bold", pad=14)
    ax.set_ylabel("Quarter-hour mean power (kW)")
    ax.set_xlabel("Target window close (UTC) · one day from the synthetic holdout")
    ax.set_xlim(grid[0], grid[-1])
    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 3)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.grid(axis="y", alpha=0.22, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c1cad0")
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.0), ncols=3, frameon=True, fontsize=9)
    return fig
