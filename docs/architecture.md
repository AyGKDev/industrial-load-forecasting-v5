# Forecasting architecture

[Back to the README](../README.md)

## Executable pipeline

```mermaid
flowchart LR
    A[Seeded synthetic generator] --> B[Validate readings and normalize to UTC]
    B --> C[Aggregate closed quarter hours]
    C --> D[Build causal features]
    C --> E[Build future target means]
    D --> F[Select chronological training and evaluation rows]
    E --> F
    F --> G[Persistence, Ridge, LightGBM and optional LSTM]
    G --> H[Score common pairs and plot synthetic forecasts]
```

The target table participates in training and retrospective scoring. Issuance features and
prediction calls depend on the feature table. A single process performs the experiment and exports
readable CSV and JSON files.

## Causal preprocessing and issuance

```mermaid
flowchart LR
    A[Validated irregular readings] --> B["Window closes at t"]
    B --> C["Mean of valid readings in [t−15, t)"]
    B --> D[Valid count and time since last valid reading]
    C --> E["Forecast anchor at t"]
    D --> F[Trailing features at t]
    E --> F
    E --> G[Four forecasts]
    F --> G
```

```mermaid
flowchart LR
    A[Observed quarter hour] --> T[Issue at t]
    T --> H15[Next quarter closes at t + 15 min]
    H15 --> H30[Quarter closes at t + 30 min]
    H30 --> H45[Quarter closes at t + 45 min]
    H45 --> H60[Quarter closes at t + 60 min]
```

| Lead | Target interval | Target label |
| --- | --- | --- |
| 15 min | `[t, t+15 min)` | `t+15 min` |
| 30 min | `[t+15 min, t+30 min)` | `t+30 min` |
| 45 min | `[t+30 min, t+45 min)` | `t+45 min` |
| 60 min | `[t+45 min, t+60 min)` | `t+60 min` |

A reading at `t` can enter a target window and first becomes available to forecast inputs after
that bin closes. Empty bins carry zero valid observations and unobserved mean power. The age
feature carries forward the timestamp of the last valid observation.

## Chronological validation

```mermaid
flowchart TB
    A["Days 0–42 training prefix"] --> B["Days 42–49 development 1"]
    C["Days 0–49 training prefix"] --> D["Days 49–56 development 2"]
    E["Days 0–56 training prefix"] --> F["Days 56–63 development 3"]
    G["Days 0–63 training prefix"] --> H["Days 63–84 final holdout"]
    J["Each training row passes a strict last-target close check"] -.-> A & C & E & G
```

Days are relative to the generated scenario. The 21-day profile uses the same proportional
boundaries rounded down to whole days. Origins start at each evaluation boundary, and the
latest admissible evaluation target closes at the end boundary. The recipes are fixed before
the run. Each split fits its own training preprocessing and regime thresholds.

## Horizon-specific LightGBM residuals

```mermaid
flowchart LR
    X[One causal feature row] --> T15[15-minute tree model]
    X --> T30[30-minute tree model]
    X --> T45[45-minute tree model]
    X --> T60[60-minute tree model]
    T15 & T30 & T45 & T60 --> R[Four residual estimates]
    A[Persistence anchor] --> S[Add anchor to each residual]
    R --> S
    S --> P[Absolute forecasts in kW]
```

The training label at each lead is the realized target mean minus its issuance anchor. Learned
models therefore estimate an adjustment to the same baseline.

## Optional LSTM ensemble

```mermaid
flowchart LR
    A[16 completed bins ending at issuance] --> B[Training-fitted imputation and scaling]
    B --> C[Seed 1 · 16-unit LSTM and four-output dense layer]
    B --> D[Seed 2 · 16-unit LSTM and four-output dense layer]
    C & D --> E[Mean of four residual estimates in kW]
    E --> F[Add persistence anchor]
```

Each network uses the same six inputs and five training epochs. Inputs include the latest mean,
coverage, age, a missing-load flag, and two clock features. Both networks use training-fitted
scaling and a common residual scale. The demo fits the ensemble on the final synthetic training
prefix.

## Proposed shadow pilot

This diagram describes a future observational pilot.

```mermaid
flowchart LR
    A[Meter event stream] --> B[Arrival and input-quality checks]
    B --> C[Issue candidate forecasts and persistence reference]
    C --> D[Log forecast, quality flags, and model version]
    E[Validated outcomes when available] --> F[Delayed scoring]
    D --> F
    F --> G[Monitor error by lead, coverage and drift]
    G --> H[Review evidence before operational use]
```

An absent recent anchor would trigger a missing-forecast flag. A failed learned forecast could
fall back to persistence when suitable input is available. A pilot would measure arrival delay,
missing forecasts, false alerts and performance across operating conditions before any
operational decision.
