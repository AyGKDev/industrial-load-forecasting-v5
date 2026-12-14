"""Synthetic measurements and the UTC input contract."""

import numpy as np
import pandas as pd

DEFAULT_SEED = 2718
DEFAULT_DAYS = 84
SMOKE_DAYS = 21
START = pd.Timestamp("2031-01-06", tz="UTC")
TIMESTAMP = "timestamp"
LOAD = "load_kw"
COVARIATES = ("current_a", "temperature_c", "humidity_pct")


def generate_measurements(
    *, seed: int = DEFAULT_SEED, days: int = DEFAULT_DAYS, covariates: bool = False
) -> pd.DataFrame:
    """Simulate a fictional factory on a minute grid, then degrade its observations."""
    if seed < 0 or days < 1:
        raise ValueError("Expected a nonnegative seed and a positive number of days.")

    rng = np.random.default_rng(seed)
    index = pd.date_range(START, periods=days * 1440, freq="min")
    hour = np.asarray(index.hour + index.minute / 60)
    weekday = np.asarray(index.dayofweek < 5)
    staffed = (hour >= 6) & (hour < 20)
    day = np.arange(len(index)) // 1440

    temperature = 17 + 6 * np.sin((hour - 9) * np.pi / 12) + 2 * np.sin(day * np.pi / 15)
    humidity = np.clip(65 - 1.5 * (temperature - 17) + rng.normal(0, 3, len(index)), 20, 95)
    shift_load = np.where(weekday, 42.0, 19.0)
    day_offsets = rng.normal(0, 4, days)
    load = (
        36
        + day_offsets[day]
        + staffed * shift_load
        + 5 * np.sin((hour - 6) * np.pi / 12)
        + 0.45 * np.maximum(temperature - 18, 0)
        + rng.normal(0, 2.4, len(index))
    )

    for date in range(days):
        base = date * 1440
        start = base + int(rng.integers(480, 990))
        duration = int(rng.integers(12, 36))
        size = rng.uniform(14, 32)
        load[start : start + duration] += size * np.linspace(0.4, 1.0, duration)
        load[start + duration : start + duration + 22] += size * np.linspace(1, 0, 22)

    keep = rng.random(len(index)) < np.where(staffed, 0.88, 0.72)
    for base in range(0, len(index), 4 * 1440):
        start = base + int(rng.integers(40, 1400))
        keep[start : start + int(rng.integers(20, 65))] = False
    keep[[0, -1]] = True

    offsets = rng.integers(-12, 13, len(index))
    offsets[0] = 0
    timestamps = index + pd.to_timedelta(offsets, unit="s")
    frame = pd.DataFrame({TIMESTAMP: timestamps, LOAD: np.round(np.maximum(load, 0), 3)})
    frame.loc[(rng.random(len(index)) < 0.011) & keep, LOAD] = np.nan
    if covariates:
        frame["current_a"] = np.round(1.7 * load + rng.normal(0, 5, len(index)), 3)
        frame["temperature_c"] = np.round(temperature, 3)
        frame["humidity_pct"] = np.round(humidity, 3)
    return frame.loc[keep].reset_index(drop=True)


def validate_measurements(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate measurement columns and return a copy indexed by UTC timestamp."""
    if frame.empty or not {TIMESTAMP, LOAD}.issubset(frame):
        raise ValueError("Expected nonempty timestamp and load_kw columns.")
    time = frame[TIMESTAMP]
    if not isinstance(time.dtype, pd.DatetimeTZDtype):
        if not time.astype("string").str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", na=False).all():
            raise ValueError("Timestamps must include a UTC offset or Z suffix.")
    try:
        index = pd.DatetimeIndex(pd.to_datetime(time, utc=True, format="mixed"), name=TIMESTAMP)
    except (ValueError, TypeError) as exc:
        raise ValueError("Invalid measurement timestamp.") from exc

    if index.hasnans or index.has_duplicates or not index.is_monotonic_increasing:
        raise ValueError("Timestamps must be valid, unique, and increasing.")

    columns = [LOAD, *(name for name in COVARIATES if name in frame)]
    try:
        values = frame[columns].apply(pd.to_numeric).astype(float)
    except (ValueError, TypeError) as exc:
        raise ValueError("Measurement values must be numeric or missing.") from exc

    if np.isinf(values.to_numpy()).any() or values[LOAD].lt(0).any():
        raise ValueError("Expected finite measurements and nonnegative load.")
    return values.set_axis(index)
