"""Clean and impute buoy data."""

import pandas as pd


def drop_duplicate_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the last entry when duplicate dates exist per buoy."""
    if "buoy_id" in df.columns:
        return df.drop_duplicates(subset=["buoy_id", "date"], keep="last")
    return df.drop_duplicates(subset=["date"], keep="last")


def reindex_to_daily(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure a continuous daily DatetimeIndex with no gaps."""
    df = df.set_index("date")
    full_range = pd.date_range(df.index.min(), df.index.max(), freq="D")
    df = df.reindex(full_range)
    df.index.name = "date"
    return df.reset_index()


def impute_missing(df: pd.DataFrame, max_gap: int = 3) -> pd.DataFrame:
    """
    Impute missing numeric values.
    - Gaps <= max_gap days: linear interpolation (time-series continuity).
    - Larger gaps: forward-fill then backward-fill as last resort.
    Missing indicator columns are added for every numeric column with NaNs.
    """
    numeric_cols = df.select_dtypes(include="number").columns.tolist()

    for col in numeric_cols:
        if df[col].isna().any():
            df[f"{col}_missing"] = df[col].isna().astype(int)
            df[col] = (
                df[col]
                .interpolate(method="linear", limit=max_gap, limit_direction="both")
                .ffill()
                .bfill()
            )

    return df


def preprocess(df: pd.DataFrame, max_gap: int = 3) -> pd.DataFrame:
    """Full preprocessing pipeline for wide-format data."""
    df = drop_duplicate_dates(df)
    df = reindex_to_daily(df)
    df = impute_missing(df, max_gap=max_gap)
    return df
