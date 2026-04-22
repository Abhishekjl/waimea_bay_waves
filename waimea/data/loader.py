"""Load buoy data from CSV files."""

from pathlib import Path

import pandas as pd

# Buoy ID for Waimea Bay (target buoy — one of the three North Shore Oahu buoys)
WAIMEA_BUOY_ID = "waimea"


def load_long(path: str | Path) -> pd.DataFrame:
    """Load buoy-data.csv (long format, one row per buoy per day)."""
    df = pd.read_csv(path, parse_dates=["date"])
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    df = df.sort_values(["buoy_id", "date"]).reset_index(drop=True)
    return df


def load_wide(path: str | Path) -> pd.DataFrame:
    """Load wide.csv (one row per day, all buoys as columns)."""
    df = pd.read_csv(path, parse_dates=["date"])
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    df = df.sort_values("date").reset_index(drop=True)
    return df


def get_target_series(wide: pd.DataFrame, target_col: str) -> pd.Series:
    """Extract the target column (Waimea wave height) as a Series indexed by date."""
    if target_col not in wide.columns:
        available = [c for c in wide.columns if "wave_height" in c or "wh" in c]
        raise ValueError(
            f"Target column '{target_col}' not found. "
            f"Columns with wave height: {available}"
        )
    return wide.set_index("date")[target_col]
