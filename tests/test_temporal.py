import numpy as np
import pandas as pd

from industrial_forecasting.data import validate_measurements
from industrial_forecasting.temporal import (
    ANCHOR,
    HORIZONS,
    Split,
    aggregate_quarters,
    evaluation_origins,
    evaluation_pairs,
    forecast_targets,
    historical_features,
    training_origins,
)


def timestamp(clock):
    return pd.Timestamp(f"2031-01-06T{clock}:00Z")


def make_quarters(times, values):
    raw = pd.DataFrame({"timestamp": [timestamp(t) for t in times], "load_kw": values})
    return aggregate_quarters(validate_measurements(raw))


def test_anchor_excludes_reading_at_issuance():
    quarters = make_quarters(["00:00", "00:14", "00:15", "00:29", "00:30"], [2, 6, 40, 60, 100])
    assert quarters.loc[timestamp("00:15"), "load_kw"] == 4
    assert quarters.loc[timestamp("00:30"), "load_kw"] == 50
    assert quarters.loc[timestamp("00:15"), "observation_count"] == 2


def test_empty_and_invalid_bins_remain_unobserved():
    quarters = make_quarters(["00:04", "00:18", "00:45"], [12, np.nan, 19])
    assert quarters.loc[timestamp("00:30"), "observation_count"] == 0
    assert quarters.loc[timestamp("00:45"), "missing_load"]
    assert quarters.loc[timestamp("00:45"), "age_minutes"] == 41
    assert np.isnan(quarters.loc[timestamp("00:45"), "load_kw"])
    assert np.isnan(forecast_targets(quarters).loc[timestamp("00:15"), 15])


def test_future_perturbation_leaves_preissuance_features_identical():
    times = ["00:00", "00:15", "00:30", "00:45", "01:00"]
    left = historical_features(make_quarters(times, [2, 4, 6, 8, 10]))
    right = historical_features(make_quarters(times + ["01:30"], [2, 4, 600, 800, 1000, 2000]))
    issuance = timestamp("00:30")
    pd.testing.assert_frame_equal(left.loc[:issuance], right.loc[:issuance])
    assert left.loc[issuance, ANCHOR] == 4
    assert left.loc[issuance, "load_lag_1"] == 2


def test_targets_are_four_subsequent_quarter_hour_means():
    times = ["00:00", "00:15", "00:30", "00:45", "01:00", "01:15"]
    quarters = make_quarters(times, [3, 11, 22, 33, 44, 55])
    labels = forecast_targets(quarters)
    assert tuple(labels.columns) == HORIZONS
    assert labels.loc[timestamp("00:15")].tolist() == [11, 22, 33, 44]
    assert labels.iloc[-1].isna().all()


def test_split_purges_boundary_touching_training_targets():
    times = [
        stamp.strftime("%H:%M")
        for stamp in pd.date_range(timestamp("00:00"), timestamp("03:00"), freq="15min")
    ]
    quarters = make_quarters(times, np.arange(len(times)))
    features, targets = historical_features(quarters), forecast_targets(quarters)
    split = Split("example", timestamp("01:45"), timestamp("03:00"))
    train = training_origins(features, targets, split)
    assert train.tolist() == [timestamp("00:15"), timestamp("00:30")]
    origins = evaluation_origins(features, split)
    assert origins[0] == split.start and origins[-1] == timestamp("02:45")
    mask = evaluation_pairs(targets, origins, split)
    assert mask.loc[timestamp("02:00"), 60]
    assert not mask.loc[timestamp("02:15"), 60]
    assert mask.loc[timestamp("02:45"), 15]


def test_missing_anchor_blocks_issuance_even_with_observable_targets():
    quarters = make_quarters(["00:00", "00:30", "00:45"], [12, 16, 18])
    features = historical_features(quarters)
    targets = forecast_targets(quarters)
    split = Split("example", timestamp("00:15"), timestamp("01:00"))
    assert targets.loc[timestamp("00:30"), 15] == 16
    assert timestamp("00:30") not in evaluation_origins(features, split)
