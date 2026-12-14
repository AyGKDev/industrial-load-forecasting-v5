# Short-Term Industrial Load Forecasting — Machine Learning & Deep Learning

[Lire en français](README_FR.md)

Forecast the average electrical load of a fictional factory at **15, 30, 45, and 60 minutes**.
Short-lead forecasts give operators a view of upcoming demand changes for monitoring and planning.
This portfolio turns that problem into a reproducible CPU benchmark with explicit rules for what each
forecast can know.

- **Causal inputs.** Irregular readings become right-labeled quarter-hour bins with coverage and
  observation age. Each forecast uses only measurements available at issuance.
- **Comparable evaluation.** Expanding chronological folds, target purging, and a final holdout
  keep model comparisons on the same observed forecast–target pairs.
- **Models.** Compare persistence with Ridge and four LightGBM residual models. Add a small
  two-member LSTM ensemble with the optional neural install.

![Synthetic 30-minute forecasts and observations across one holdout day](docs/images/synthetic_forecasts.png)

## Quick start

Use Python 3.12 or 3.13 on Linux. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
forecast-demo run --output-dir outputs/demo
```

The default command trains and scores the tabular models and writes synthetic measurements,
forecasts, metrics by horizon and regime, runtimes, and a plot. It runs locally on CPU after
installation. Use `--smoke` for a 21-day version or `--covariates` to include fictional
electrical and weather signals.

```bash
forecast-demo generate --output outputs/synthetic_measurements.csv
python -m pip install ".[neural]"
forecast-demo run --lstm --output-dir outputs/neural
```

## Forecasting contract

At issue time `t`, the anchor is the observed mean over `[t−15 min, t)`. Lead `h` targets the
bin `[t+h−15 min, t+h)`. The pipeline uses trailing lags, rolling statistics, calendar features, and
measurement-quality features. Origins with an unobserved anchor are skipped. A missing target
excludes the corresponding horizon from common-pair scoring. [Pipeline and diagrams](docs/architecture.md)

## Experiments and results

The default scenario generates 84 days from a fixed seed. The schedule includes day and night
operations, weekday and weekend patterns, rapid changes, jitter, sensor outages, and missing
values. The public benchmark uses fictional inputs and reports RMSE and MAE by horizon, macro-RMSE,
and errors for stationary and large-ramp subsets. The prior industrial research informs the
methodology. Its measurements, models, and results remain private.

See the [synthetic results and limitations](docs/synthetic_results.md), the
[methodology and research lessons](docs/methodology.md), and the
[local verification record](docs/verification.md).

## Run the notebook

```bash
python -m pip install ".[notebook]"
jupyter nbconvert --to notebook --execute notebooks/synthetic_forecasting.ipynb \
  --output-dir=outputs --output=synthetic_forecasting.executed
```

The [notebook](notebooks/synthetic_forecasting.ipynb) walks through quality checks, causal
forecasting, and evaluation on the smoke profile. For an interactive session, open it in a Jupyter
frontend with the same environment. Its first cell documents Colab setup for the released
repository.

## Tests and repository layout

```bash
python -m pip install ".[dev]"
ruff check .
ruff format --check .
pytest -q
```

| Path | Contents |
| --- | --- |
| [`src/industrial_forecasting/`](src/industrial_forecasting/) | Generator, time contract, models, scoring, plots, and CLI |
| [`notebooks/`](notebooks/) | Executable synthetic walkthrough |
| [`docs/`](docs/) | Diagrams, methodology, results, and verification |
| [`tests/`](tests/) | Causality, validation, model, and workflow tests |
| [GitHub Actions workflow](.github/workflows/ci.yml) | Installation, Ruff, tests, and synthetic smoke test |

## Future work

The [proposed shadow pilot](docs/architecture.md#proposed-shadow-pilot) describes how an observer
could log forecasts, track input quality and drift, and evaluate the persistence fallback before
any operational use. The pilot remains a design proposal.

**Author** · [AyGKDev](https://github.com/AyGKDev)
