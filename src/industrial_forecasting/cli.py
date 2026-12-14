"""Command line entry points for synthetic generation and scoring."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

from .data import DEFAULT_DAYS, DEFAULT_SEED, SMOKE_DAYS, generate_measurements


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Causal forecasting on synthetic measurements")
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="Write fictional measurements to CSV")
    generate.add_argument("--output", type=Path, default=Path("outputs/synthetic_measurements.csv"))
    generate.add_argument("--days", type=int, default=DEFAULT_DAYS)
    run = commands.add_parser("run", help="Train and score the fixed synthetic demonstration")
    run.add_argument("--output-dir", type=Path, default=Path("outputs"))
    run.add_argument("--smoke", action="store_true", help="Use a smaller synthetic scenario")
    run.add_argument("--lstm", action="store_true", help="Fit two optional CPU LSTM members")
    for command in (generate, run):
        command.add_argument("--seed", type=int, default=DEFAULT_SEED)
        command.add_argument("--covariates", action="store_true")

    args = parser.parse_args(argv)
    try:
        if args.command == "generate":
            measurements = generate_measurements(
                seed=args.seed,
                days=args.days,
                covariates=args.covariates,
            )
            args.output.parent.mkdir(parents=True, exist_ok=True)
            measurements.to_csv(args.output, index=False)
            print(f"{len(measurements):,} synthetic measurement rows written to {args.output}")
        else:
            _run(args)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f"forecast-demo: {exc}\n")


def _run(args: argparse.Namespace) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .pipeline import run_demo
    from .plots import plot_forecasts

    days = SMOKE_DAYS if args.smoke else DEFAULT_DAYS
    result = run_demo(seed=args.seed, days=days, covariates=args.covariates, include_lstm=args.lstm)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in (
        ("measurements", result.measurements),
        ("predictions", result.predictions),
        ("horizon_metrics", result.horizon_metrics),
        ("macro_metrics", result.macro_metrics),
        ("runtimes", result.runtimes),
        ("regime_thresholds", result.regime_thresholds),
    ):
        frame.to_csv(out / f"synthetic_{name}.csv", index=False)
    fig = plot_forecasts(result.predictions)
    fig.savefig(out / "synthetic_forecasts.png", dpi=160)
    plt.close(fig)

    packages = ["numpy", "pandas", "scikit-learn", "lightgbm", "matplotlib"]
    if args.lstm:
        packages.append("tensorflow-cpu")
    metadata = {
        "data": "synthetic",
        "seed": args.seed,
        "days": days,
        "covariates": args.covariates,
        "lstm": args.lstm,
        "wall_seconds": result.wall_seconds,
        "versions": {package: version(package) for package in packages},
    }
    (out / "synthetic_run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    metrics = result.macro_metrics.query("split == 'holdout' and regime == 'all'")
    print("Synthetic holdout. Errors are reported in kW.")
    print(
        metrics[["model", "pairs", "macro_rmse_kw", "macro_mae_kw"]].to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        )
    )
    print(f"Benchmark wall time {result.wall_seconds:.2f}s. Synthetic outputs written to {out}.")


if __name__ == "__main__":
    main()
