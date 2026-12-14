"""Right-labeled bins, causal features and chronological scoring boundaries."""

from dataclasses import dataclass
from datetime import timedelta

import numpy as np
import pandas as pd

from .data import COVARIATES, LOAD

STEP = timedelta(minutes=15)
HORIZONS = (15, 30, 45, 60)
ANCHOR = "anchor_kw"


@dataclass(frozen=True)
class Split:
    name: str
    start: pd.Timestamp
    end: pd.Timestamp


def aggregate_quarters(measurements: pd.DataFrame) -> pd.DataFrame:
    """Summarize each half-open interval and record age at its right edge."""
    windows = measurements.resample(STEP, closed="left", label="right")
    quarters = windows.mean()
    quarters["observation_count"] = windows[LOAD].count()
    quarters["missing_load"] = quarters[LOAD].isna()
    observed_at = measurements.index.to_series().where(measurements[LOAD].notna())
    last_seen = observed_at.resample(STEP, closed="left", label="right").max().ffill()
    quarters["age_minutes"] = (quarters.index.to_series() - last_seen).dt.total_seconds() / 60
    quarters.index.name = "issued_at"
    return quarters


def historical_features(quarters: pd.DataFrame) -> pd.DataFrame:
    """Use only the closed bin at issuance and earlier bins."""
    load = quarters[LOAD]
    features = quarters[["observation_count", "age_minutes", "missing_load"]].astype(float)
    features[ANCHOR] = load
    for lag in (1, 2, 4, 8, 16, 96, 672):
        features[f"load_lag_{lag}"] = load.shift(lag)
    for width in (4, 16):
        trailing = load.rolling(width, min_periods=2)
        features[f"load_mean_{width}"] = trailing.mean()
        features[f"load_std_{width}"] = trailing.std(ddof=0)
    index = quarters.index
    clock = (index.hour * 60 + index.minute) * (2 * np.pi / 1440)
    week = index.dayofweek * (2 * np.pi / 7)
    features["clock_sin"], features["clock_cos"] = np.sin(clock), np.cos(clock)
    features["week_sin"], features["week_cos"] = np.sin(week), np.cos(week)
    for name in COVARIATES:
        if name in quarters:
            features[name] = quarters[name]
    return features


def forecast_targets(quarters: pd.DataFrame) -> pd.DataFrame:
    """Return the observed means of four subsequent, non-overlapping bins."""
    return pd.DataFrame(
        {lead: quarters[LOAD].shift(-(lead // 15)) for lead in HORIZONS},
        index=quarters.index,
    )


def demo_splits(index: pd.DatetimeIndex) -> tuple[Split, ...]:
    """Allocate three expanding development windows and a final holdout."""
    start = (index[0] - STEP).normalize()
    end = index[-1].ceil("D")
    days = (end - start).days
    if days < 21:
        raise ValueError("The demonstration requires at least 21 days.")
    boundaries = [
        start + timedelta(days=offset)
        for offset in (days // 2, 7 * days // 12, 2 * days // 3, 3 * days // 4, days)
    ]
    names = ("development_1", "development_2", "development_3", "holdout")
    return tuple(
        Split(name, left, right)
        for name, left, right in zip(names, boundaries[:-1], boundaries[1:], strict=True)
    )


def training_origins(
    features: pd.DataFrame, targets: pd.DataFrame, split: Split
) -> pd.DatetimeIndex:
    """Select complete target vectors that close strictly before the next split."""
    ends = features.index + timedelta(minutes=max(HORIZONS))
    mask = (ends < split.start) & features[ANCHOR].notna() & targets.notna().all(axis=1)
    return features.index[mask]


def evaluation_origins(features: pd.DataFrame, split: Split) -> pd.DatetimeIndex:
    eligible = features[ANCHOR].notna() & (features.index >= split.start)
    return features.index[eligible & (features.index < split.end)]


def evaluation_pairs(
    targets: pd.DataFrame, origins: pd.DatetimeIndex, split: Split
) -> pd.DataFrame:
    """Use one observed-target mask for every model in the scoring split."""
    mask = targets.loc[origins].notna()
    for lead in HORIZONS:
        mask[lead] &= origins + timedelta(minutes=lead) <= split.end
    return mask
