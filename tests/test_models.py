import numpy as np
import pandas as pd

from industrial_forecasting.evaluation import error_metrics, regime_thresholds
from industrial_forecasting.models import fit_lightgbm, fit_ridge, persistence
from industrial_forecasting.neural import HISTORY, INPUTS, sequences
from industrial_forecasting.temporal import ANCHOR, HORIZONS


def test_persistence_repeats_anchor():
    ans = persistence(pd.DataFrame({ANCHOR: [7.0, 14.0]}))
    np.testing.assert_array_equal(ans, [[7.0] * 4, [14.0] * 4])


def test_models_return_one_numeric_prediction_per_horizon():
    data = pd.DataFrame({ANCHOR: np.arange(160, dtype=float), "coverage": np.nan})
    actual = np.column_stack([data[ANCHOR] / lead for lead in HORIZONS])
    for model in (fit_ridge(data, actual), fit_lightgbm(data, actual, seed=4)):
        predictions = model.predict(data.iloc[:8])
        assert predictions.shape == (8, 4)
        assert np.isfinite(predictions).all()


def test_metric_calculation_and_empty_strata():
    rmse, mae = error_metrics(np.array([0, 1]), np.array([3, 5]))
    assert np.isclose(rmse, np.sqrt(12.5))
    assert mae == 3.5
    assert np.isnan(error_metrics(np.array([]), np.array([]))).all()


def test_magnitude_cutoffs_are_per_horizon():
    residuals = np.tile([-4.0, -2, -1, 1], (4, 1)).T
    residuals[:, 1] *= 2
    bands = regime_thresholds(residuals)
    assert tuple(bands.index) == HORIZONS
    np.testing.assert_allclose(bands.loc[30], 2 * bands.loc[15])


def test_neural_histories_end_at_issuance_and_pad_only_the_left_side():
    index = pd.date_range("2031-01-06", periods=20, freq="15min", tz="UTC")
    features = pd.DataFrame(np.tile(np.arange(20), (len(INPUTS), 1)).T, index=index, columns=INPUTS)
    result = sequences(features, index[[0, 17]])
    assert result.shape == (2, HISTORY, len(INPUTS))
    assert np.isnan(result[0, :-1]).all()
    np.testing.assert_array_equal(result[1, :, 0], np.arange(2, 18))
