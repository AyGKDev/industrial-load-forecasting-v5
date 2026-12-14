# Synthetic benchmark results

[Back to the README](../README.md) · [Protocol and model settings](methodology.md)

This 84-day run used seed 2718, the default load-only input configuration, and the optional
CPU LSTM ensemble. The generator retained 97,561 measurement rows, including 1,073 with
missing load. The median measurement interval was 63 seconds. All four systems were scored
on 8,004 common holdout origin–horizon pairs.

## Final holdout

| Model | Macro-RMSE (kW) | Macro-MAE (kW) |
| --- | ---: | ---: |
| Persistence | 9.052 | 3.591 |
| Ridge | 7.620 | 4.576 |
| LightGBM | 2.735 | 1.462 |
| LSTM ensemble | 6.141 | 3.172 |

Each lead cell shows RMSE / MAE in kW. Macro scores weight the four leads equally.

| Model | 15 min | 30 min | 45 min | 60 min |
| --- | ---: | ---: | ---: | ---: |
| Persistence | 5.741 / 1.959 | 8.377 / 3.092 | 10.269 / 4.163 | 11.820 / 5.151 |
| Ridge | 5.388 / 2.502 | 7.385 / 4.168 | 8.503 / 5.374 | 9.205 / 6.261 |
| LightGBM | 2.061 / 1.184 | 2.797 / 1.446 | 3.005 / 1.572 | 3.077 / 1.647 |
| LSTM ensemble | 5.102 / 2.333 | 6.310 / 3.147 | 6.579 / 3.505 | 6.574 / 3.703 |

## Error by realized regime

Each cell shows macro-RMSE / macro-MAE in kW. Cutoffs were derived from the training prefix.
The regime is known when the target is observed.

| Model | Stationary (1,971 pairs) | Large ramps (818 pairs) |
| --- | ---: | ---: |
| Persistence | 0.273 / 0.236 | 27.804 / 24.369 |
| Ridge | 3.870 / 2.908 | 20.431 / 17.531 |
| LightGBM | 1.053 / 0.849 | 7.098 / 4.494 |
| LSTM ensemble | 2.580 / 1.279 | 16.595 / 14.252 |

LightGBM had the smallest overall errors in this simulation. The fictional plant has a recurring
shift schedule, and the model can use clock features and past load to anticipate many of those
changes. Persistence stayed strongest on stationary pairs. Ridge reduced overall RMSE and
large-ramp error while increasing overall MAE relative to persistence. Some unscheduled pulses
remain hard to anticipate from the available inputs.

## Local CPU timing

Holdout fit and batch forecast measurements are from one Linux Intel Core i5-10210U run.
The inputs are 5,943 training anchors and 2,009 forecast origins. Ridge and LightGBM timings use
already-built tabular features. LSTM timing includes building sequences and initializing the
backend. These are demonstration runtimes.

| Model | Fit (s) | Batch forecast (s) |
| --- | ---: | ---: |
| Persistence | 0.000 | 0.001 |
| Ridge | 0.024 | 0.004 |
| LightGBM | 0.649 | 0.045 |
| LSTM ensemble | 19.062 | 0.275 |

## Limits

The simulator uses an arithmetic mean of available readings. A time-weighted meter estimator
would answer a different measurement question. The experiment uses a single default scenario
and evaluates only pairs with observed outcomes. It does not estimate model performance during
unobserved gaps, under a meter replacement, or on a different operating schedule. All numerical
evidence here applies exclusively to the synthetic demonstration.
