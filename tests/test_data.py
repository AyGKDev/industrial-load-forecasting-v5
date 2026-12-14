from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from industrial_forecasting.data import generate_measurements, validate_measurements


def test_generator_is_seeded_and_has_irregular_missing_measurements():
    raw = generate_measurements(seed=12, days=2)
    pd.testing.assert_frame_equal(raw, generate_measurements(seed=12, days=2))
    assert not raw.equals(generate_measurements(seed=13, days=2))
    assert raw["load_kw"].isna().any()
    assert raw["timestamp"].diff().dropna().nunique() > 10
    assert raw["timestamp"].diff().max() > timedelta(minutes=15)


def test_scalar_covariates_are_optional():
    base = generate_measurements(seed=12, days=2)
    enriched = generate_measurements(seed=12, days=2, covariates=True)
    assert set(enriched.columns) - set(base.columns) == {
        "current_a",
        "temperature_c",
        "humidity_pct",
    }
    pd.testing.assert_frame_equal(base, enriched[base.columns])


def test_validation_accepts_offsets_and_missing_power():
    raw = pd.DataFrame(
        {
            "timestamp": ["2031-04-10T03:00:00+02:00", "2031-04-10T01:05:00Z"],
            "load_kw": [42.0, np.nan],
        }
    )
    normalized = validate_measurements(raw)
    assert normalized.index[0] == pd.Timestamp("2031-04-10T01:00:00Z")
    assert str(normalized.index.tz) == "UTC"
    assert pd.isna(normalized["load_kw"].iloc[-1])


@pytest.mark.parametrize(
    ("timestamps", "values", "message"),
    [
        (["2031-01-06 00:05"], [12], "offset"),
        (["damagedZ"], [12], "Invalid measurement timestamp"),
        (["2031-01-06T00:00Z", "2031-01-06T00:00Z"], [12, 13], "unique"),
        (["2031-01-06T00:30Z", "2031-01-06T00:00Z"], [12, 13], "increasing"),
        (["2031-01-06T00:05Z"], [-1], "nonnegative"),
        (["2031-01-06T00:05Z"], [np.inf], "finite"),
        (["2031-01-06T00:05Z"], ["bad"], "numeric"),
    ],
)
def test_malformed_measurements_are_rejected(timestamps, values, message):
    with pytest.raises(ValueError, match=message):
        validate_measurements(pd.DataFrame({"timestamp": timestamps, "load_kw": values}))
