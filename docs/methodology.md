# Methodology and research lessons

[Back to the README](../README.md) · [Synthetic results](synthetic_results.md)

The original research evolved from a notebook-centered comparison to a time-indexed forecasting
contract with defined availability, chronological splits, matched targets and frozen evaluation.
The public implementation demonstrates these principles through an independently generated factory
scenario. The design review below describes transferable lessons.

| Question | Design lesson |
| --- | --- |
| Can a future reading change an input? | Two-sided gap filling can bring later observations into training or inference. Define what is known at issuance and test this by perturbing future readings. |
| Can a target cross a split boundary? | Index targets by their closing time and purge training origins whose labels reach the next period. Fit imputers and scalers on the training prefix. |
| Do finer inputs or longer histories help? | Resolution trades signal detail against sparsity. Longer histories add context and extend the warm-up period. Compare them on shared origins and hold other choices fixed. |
| Which electrical inputs are useful? | Test feature families separately. Use only measurements available at issuance, and track eligibility changes when adding a sensor. |
| Can weather information transfer to operations? | Treat recent observations and forecast products as distinct data. Audit the issue time and availability of a weather forecast before using it. This demo includes optional observed synthetic weather. |
| Does the loss reflect the forecast objective? | Standardizing each horizon changes its weight in the training objective. Report errors in kW and keep the scoring definition fixed when comparing losses. |
| Is there enough training history? | Use nested training fractions and the same chronological evaluation set for learning curves. Added history can improve precision or introduce a mismatched operating regime. |
| What does an ensemble contribute? | Compare individual seeds and their averaged predictions on the same pairs. A two-seed ensemble in this demo illustrates averaging with a bounded CPU budget. |
| Which models generalize across regimes? | Report performance across later time blocks and compare each model with persistence. Routine conditions may favor a strong baseline even when a learned model improves specific events. |
| What belongs in the final record? | Preserve failed ablations, precise score populations, and comparisons that change across time. Keep development estimates, retrospective evaluation, and prospective pilot evidence distinct. |

## Public synthetic protocol

The 84-day case begins at a fictional UTC origin. A seeded generator constructs a latent minute
grid with a weekday schedule, daily offsets and short pulses. It jitters timestamps by up to
12 seconds, drops readings at random, inserts multi-bin outages and masks some retained load
values. Optional covariates keep the generated load and timestamp population fixed. They represent
simulated current, temperature and humidity available as observations.

Quarter means use arithmetic means of the available readings. The count and age describe sampling
quality. Training uses an observed anchor and all four valid targets. Evaluation uses the same
per-horizon mask for every system. Missing features remain absent until the model handles them.
Ridge and LSTM use training-only imputation and scaling. LightGBM uses native missing-value
handling.

| Settings | Fixed recipe |
| --- | --- |
| Persistence | Repeat the latest valid quarter-hour mean |
| Ridge | Joint four-output residual regression with `alpha=10` |
| LightGBM | Four residual regressors, 90 trees each, 12 leaves, learning rate 0.07, minimum 30 samples per leaf |
| Optional LSTM | Two members, 16 closed bins per sequence, 16 LSTM units and four dense residual outputs, Adam and MSE, five epochs, batches of 64 |

Each horizon uses the training 25th and 90th percentiles of absolute target change from the
persistence anchor. The stationary subset is at or below the lower cutoff, and the large-ramp
subset is at or above the upper cutoff. If the cutoffs coincide, the large-ramp label takes
precedence. These labels are assigned during scoring. A missing subset is reported with zero
pairs and an undefined error. Macro errors are arithmetic means of the available horizon
errors, with the number of represented horizons reported alongside them.
