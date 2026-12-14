"""Common-pair error metrics and evaluation-only regime labels."""

from datetime import timedelta

import numpy as np
import pandas as pd

from .temporal import HORIZONS, Split

REGIMES = ("all", "stationary", "large_ramp")


def error_metrics(actual: np.ndarray, predicted: np.ndarray) -> tuple[float, float]:
    if actual.size == 0:
        return np.nan, np.nan
    error = predicted - actual
    return float(np.sqrt(np.mean(error**2))), float(np.mean(np.abs(error)))


def regime_thresholds(residuals: np.ndarray) -> pd.DataFrame:
    """Freeze separate magnitude cutoffs per horizon from training targets."""
    cutoffs = np.quantile(np.abs(residuals), [0.25, 0.90], axis=0)
    return pd.DataFrame(cutoffs.T, index=HORIZONS, columns=["stationary_kw", "large_ramp_kw"])


def prediction_rows(
    split: Split,
    model: str,
    origins: pd.DatetimeIndex,
    actuals: pd.DataFrame,
    predictions: np.ndarray,
    eligible: pd.DataFrame,
    anchors: np.ndarray,
    thresholds: pd.DataFrame,
) -> pd.DataFrame:
    """Write one record per eligible pair, using realized regimes only as labels."""
    if predictions.shape != actuals.shape or not np.isfinite(predictions).all():
        raise ValueError(f"{model} must return finite forecasts for the complete origin panel.")

    frames = []
    for column, lead in enumerate(HORIZONS):
        mask = eligible[lead].to_numpy()
        actual = actuals[lead].to_numpy()[mask]
        change = np.abs(actual - anchors[mask])
        lower, upper = thresholds.loc[lead]
        regime = np.select(
            [change >= upper, change <= lower], ["large_ramp", "stationary"], default="ordinary"
        )
        frames.append(
            pd.DataFrame(
                {
                    "split": split.name,
                    "model": model,
                    "issued_at": origins[mask],
                    "target_end": origins[mask] + timedelta(minutes=lead),
                    "horizon_minutes": lead,
                    "actual_kw": actual,
                    "forecast_kw": predictions[mask, column],
                    "regime": regime,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def score_predictions(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for (split, model), panel in predictions.groupby(["split", "model"], sort=False):
        for lead in HORIZONS:
            lead_rows = panel[panel["horizon_minutes"] == lead]
            for regime in REGIMES:
                selected = (
                    lead_rows if regime == "all" else lead_rows[lead_rows["regime"] == regime]
                )
                rmse, mae = error_metrics(
                    selected["actual_kw"].to_numpy(), selected["forecast_kw"].to_numpy()
                )
                rows.append((split, model, lead, regime, len(selected), rmse, mae))
    horizon = pd.DataFrame(
        rows, columns=["split", "model", "horizon_minutes", "regime", "pairs", "rmse_kw", "mae_kw"]
    )
    macro = (
        horizon.groupby(["split", "model", "regime"], sort=False)
        .agg(
            pairs=("pairs", "sum"),
            macro_rmse_kw=("rmse_kw", "mean"),
            macro_mae_kw=("mae_kw", "mean"),
            horizons_scored=("rmse_kw", "count"),
        )
        .reset_index()
    )
    return horizon, macro
