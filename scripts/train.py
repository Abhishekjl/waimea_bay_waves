"""Train the WaveForecaster and save the model to disk."""

import argparse
from pathlib import Path

from waimea import WaveForecaster


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the Waimea Bay wave forecaster.")
    p.add_argument(
        "--data", default="data/wide.csv",
        help="Path to wide.csv (default: data/wide.csv)",
    )
    p.add_argument(
        "--target", required=True,
        help="Name of the target column in wide.csv (Waimea Bay wave height column).",
    )
    p.add_argument(
        "--horizon", type=int, default=1,
        help="Forecast horizon in days (default: 1).",
    )
    p.add_argument(
        "--output", default="model.joblib",
        help="Where to save the trained model (default: model.joblib).",
    )
    p.add_argument(
        "--no-cv", action="store_true",
        help="Skip cross-validation during training.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    print(f"Training WaveForecaster (target={args.target}, horizon={args.horizon}d)")
    fc = WaveForecaster(target_col=args.target, horizon=args.horizon)
    fc.fit(args.data, cv=not args.no_cv)
    fc.save(args.output)
    print(f"Model saved to {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
