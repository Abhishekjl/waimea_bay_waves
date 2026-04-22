"""Run inference with a trained WaveForecaster."""

import argparse
from pathlib import Path

from waimea import WaveForecaster


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run wave height predictions.")
    p.add_argument(
        "--data", default="data/wide.csv",
        help="Path to wide.csv (default: data/wide.csv).",
    )
    p.add_argument(
        "--model", default="model.joblib",
        help="Path to saved model (default: model.joblib).",
    )
    p.add_argument(
        "--output", default=None,
        help="Optional path to save predictions CSV.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    print(f"Loading model from {args.model}")
    fc = WaveForecaster.load(args.model)

    print(f"Generating predictions from {args.data}")
    preds = fc.predict(args.data)

    alert_days = preds[preds["surf_alert"]]
    print(f"\nTotal days predicted: {len(preds)}")
    print(f"Surf-alert days (≥3m): {len(alert_days)}")

    if not alert_days.empty:
        print("\nUpcoming surf-alert windows:")
        print(alert_days.to_string(index=False))

    if args.output:
        preds.to_csv(args.output, index=False)
        print(f"\nPredictions saved to {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
