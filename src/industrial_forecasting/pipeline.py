"""Run the fixed synthetic benchmark and collect its artifacts."""

from dataclasses import dataclass
from time import perf_counter

import pandas as pd

from .data import DEFAULT_DAYS, DEFAULT_SEED, generate_measurements, validate_measurements
from .evaluation import prediction_rows, regime_thresholds, score_predictions
from .models import fit_lightgbm, fit_ridge, persistence
from .temporal import (
    aggregate_quarters,
    demo_splits,
    evaluation_origins,
    evaluation_pairs,
    forecast_targets,
    historical_features,
    training_origins,
)


@dataclass
class DemoResult:
    measurements: pd.DataFrame
    quarters: pd.DataFrame
    predictions: pd.DataFrame
    horizon_metrics: pd.DataFrame
    macro_metrics: pd.DataFrame
    runtimes: pd.DataFrame
    regime_thresholds: pd.DataFrame
    wall_seconds: float


def run_demo(
    *,
    seed: int = DEFAULT_SEED,
    days: int = DEFAULT_DAYS,
    covariates: bool = False,
    include_lstm: bool = False,
) -> DemoResult:
    """Evaluate fixed recipes independently on each chronological split."""
    if not 0 <= seed < 2**31 - 1:
        raise ValueError("The seed must be between 0 and 2147483646.")
    started = perf_counter()
    measurements = generate_measurements(seed=seed, days=days, covariates=covariates)
    quarters = aggregate_quarters(validate_measurements(measurements))
    features = historical_features(quarters)
    targets = forecast_targets(quarters)

    scored, runtimes, cutoffs = [], [], []
    for split in demo_splits(quarters.index):
        train = training_origins(features, targets, split)
        origins = evaluation_origins(features, split)
        eligible = evaluation_pairs(targets, origins, split)
        if train.empty or not eligible.any(axis=None):
            raise ValueError(f"{split.name} has insufficient observed targets.")

        x_train, x_eval = features.loc[train], features.loc[origins]
        actuals = targets.loc[origins]
        residuals = targets.loc[train].to_numpy() - persistence(x_train)
        thresholds = regime_thresholds(residuals)
        cutoffs.append(
            thresholds.rename_axis("horizon_minutes").reset_index().assign(split=split.name)
        )

        before = perf_counter()
        baseline = persistence(x_eval)
        runs = [("Persistence", baseline, 0.0, perf_counter() - before)]

        for name, fit in (
            ("Ridge", lambda: fit_ridge(x_train, residuals)),
            ("LightGBM", lambda: fit_lightgbm(x_train, residuals, seed)),
        ):
            before = perf_counter()
            fitted = fit()
            train_time = perf_counter() - before
            before = perf_counter()
            forecasts = baseline + fitted.predict(x_eval)
            runs.append((name, forecasts, train_time, perf_counter() - before))

        if include_lstm and split.name == "holdout":
            from .neural import fit_ensemble, sequences

            before = perf_counter()
            ensemble = fit_ensemble(sequences(features, train), residuals, seed)
            train_time = perf_counter() - before
            before = perf_counter()
            forecasts = baseline + ensemble.predict(sequences(features, origins))
            runs.append(("LSTM ensemble", forecasts, train_time, perf_counter() - before))

        for name, forecasts, training_seconds, forecast_seconds in runs:
            scored.append(
                prediction_rows(
                    split,
                    name,
                    origins,
                    actuals,
                    forecasts,
                    eligible,
                    baseline[:, 0],
                    thresholds,
                )
            )
            runtimes.append(
                (split.name, name, len(train), len(origins), training_seconds, forecast_seconds)
            )

    predictions = pd.concat(scored, ignore_index=True)
    horizon, macro = score_predictions(predictions)
    timings = pd.DataFrame(
        runtimes,
        columns=[
            "split",
            "model",
            "training_origins",
            "forecast_origins",
            "training_seconds",
            "forecast_seconds",
        ],
    )
    return DemoResult(
        measurements,
        quarters,
        predictions,
        horizon,
        macro,
        timings,
        pd.concat(cutoffs, ignore_index=True),
        perf_counter() - started,
    )
