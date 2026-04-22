"""Feature engineering for wave height forecasting."""

import numpy as np
import pandas as pd


def add_lag_features(
    df: pd.DataFrame,
    cols: list[str],
    lags: list[int] = (1, 2, 3, 7),
) -> pd.DataFrame:
    """Add lagged versions of specified columns."""
    for col in cols:
        if col not in df.columns:
            continue
        for lag in lags:
            df[f"{col}_lag{lag}"] = df[col].shift(lag)
    return df


def add_rolling_features(
    df: pd.DataFrame,
    cols: list[str],
    windows: list[int] = (3, 7, 14),
) -> pd.DataFrame:
    """Add rolling mean and std for specified columns."""
    for col in cols:
        if col not in df.columns:
            continue
        for w in windows:
            df[f"{col}_roll{w}_mean"] = df[col].shift(1).rolling(w).mean()
            df[f"{col}_roll{w}_std"] = df[col].shift(1).rolling(w).std()
    return df


def add_calendar_features(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    """Add day-of-year and month as cyclical features (captures seasonality)."""
    dates = pd.to_datetime(df[date_col])
    doy = dates.dt.dayofyear
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365)
    df["month"] = dates.dt.month
    return df


def build_features(
    df: pd.DataFrame,
    wave_height_cols: list[str],
    period_cols: list[str],
    target_col: str,
    forecast_horizon: int = 1,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Build the full feature matrix X and target y.

    forecast_horizon: how many days ahead to predict (default = next day).
    Target y is wave height at Waimea shifted back by horizon so each row's
    features align with the future observation we want to predict.
    """
    df = df.copy()

    feature_cols = wave_height_cols + period_cols
    df = add_lag_features(df, feature_cols, lags=[1, 2, 3, 7, 14])
    df = add_rolling_features(df, feature_cols, windows=[3, 7, 14])
    df = add_calendar_features(df, date_col="date")

    # Target: wave height `horizon` days in the future
    y = df[target_col].shift(-forecast_horizon)

    # Drop original raw feature cols and target to keep only engineered features
    drop_cols = [target_col] + [
        c for c in df.columns if c in feature_cols and c != target_col
    ]
    X = df.drop(columns=drop_cols, errors="ignore")

    # Drop non-numeric columns except keep date for alignment
    X = X.select_dtypes(include="number")

    # Align and drop rows where target or features are NaN
    mask = y.notna() & X.notna().all(axis=1)
    return X[mask].reset_index(drop=True), y[mask].reset_index(drop=True)
