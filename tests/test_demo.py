import json
import sys
from datetime import timedelta

import numpy as np
import pandas as pd

from industrial_forecasting.cli import main
from industrial_forecasting.data import (
    SMOKE_DAYS,
    START,
    generate_measurements,
    validate_measurements,
)
from industrial_forecasting.pipeline import run_demo
from industrial_forecasting.temporal import HORIZONS


def test_smoke_has_one_common_population():
    result = run_demo(days=SMOKE_DAYS)
    scored = result.predictions
    keys = ["split", "issued_at", "horizon_minutes"]
    assert scored.groupby(keys)["model"].count().eq(3).all()
    assert scored.groupby(keys)["regime"].nunique().eq(1).all()
    assert scored.groupby(keys)["actual_kw"].nunique().eq(1).all()
    assert "tensorflow" not in sys.modules
    assert set(scored["horizon_minutes"]) == set(HORIZONS)
    assert set(result.runtimes["split"]) == {
        "development_1",
        "development_2",
        "development_3",
        "holdout",
    }
    holdout = result.horizon_metrics.query("split == 'holdout' and regime == 'all'")
    holdout_macro = result.macro_metrics.query("split == 'holdout' and regime == 'all'")
    for model in holdout["model"].unique():
        by_horizon = holdout[holdout["model"] == model]
        macro = holdout_macro[holdout_macro["model"] == model].iloc[0]
        assert np.isclose(by_horizon["rmse_kw"].mean(), macro["macro_rmse_kw"])
        assert by_horizon["pairs"].sum() == macro["pairs"]
    assert result.regime_thresholds.groupby("split").size().eq(4).all()


def test_held_out_changes_do_not_move_regime_thresholds(monkeypatch):
    original = run_demo(days=SMOKE_DAYS)
    data = generate_measurements(days=SMOKE_DAYS)
    boundary = START + timedelta(days=3 * SMOKE_DAYS // 4)
    data.loc[data["timestamp"] >= boundary, "load_kw"] *= 3
    monkeypatch.setattr("industrial_forecasting.pipeline.generate_measurements", lambda **_: data)
    changed = run_demo(days=SMOKE_DAYS)
    pd.testing.assert_frame_equal(original.regime_thresholds, changed.regime_thresholds)
    assert not original.macro_metrics.equals(changed.macro_metrics)


def test_cli_generates_valid_csv(tmp_path):
    path = tmp_path / "measurement.csv"
    main(["generate", "--days", "2", "--seed", "12", "--output", str(path)])
    result = validate_measurements(pd.read_csv(path))
    assert len(result) > 1000


def test_cli_writes_synthetic_results_and_plot(tmp_path):
    main(["run", "--smoke", "--output-dir", str(tmp_path)])
    run = json.loads((tmp_path / "synthetic_run.json").read_text())
    assert run["data"] == "synthetic" and run["days"] == SMOKE_DAYS and not run["lstm"]
    assert (tmp_path / "synthetic_horizon_metrics.csv").is_file()
    assert (tmp_path / "synthetic_forecasts.png").read_bytes().startswith(b"\x89PNG")
