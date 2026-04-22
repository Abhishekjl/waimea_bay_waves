"""WaveForecaster: train and inference wrapper."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from waimea.data.loader import load_wide
from waimea.data.preprocessor import preprocess
from waimea.features.engineer import build_features

# Columns expected in wide.csv — adjust to actual column names after inspecting the data
_DEFAULT_WAVE_HEIGHT_COLS = []   # populated dynamically from data
_DEFAULT_PERIOD_COLS = []


class WaveForecaster:
    """
    End-to-end forecaster for Waimea Bay wave heights.

    Usage
    -----
    >>> fc = WaveForecaster(target_col="waimea_wave_height", horizon=1)
    >>> fc.fit("data/wide.csv")
    >>> preds = fc.predict("data/wide.csv")
    >>> fc.save("model.joblib")
    >>> fc2 = WaveForecaster.load("model.joblib")
    """

    def __init__(
        self,
        target_col: str,
        horizon: int = 1,
        model_params: dict[str, Any] | None = None,
    ) -> None:
        self.target_col = target_col
        self.horizon = horizon
        self.model_params = model_params or {
            "n_estimators": 400,
            "learning_rate": 0.05,
            "max_depth": 5,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
            "n_jobs": -1,
        }
        self._pipeline: Pipeline | None = None
        self._feature_cols: list[str] = []
        self._wave_height_cols: list[str] = []
        self._period_cols: list[str] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, wide_csv: str | Path, cv: bool = True) -> "WaveForecaster":
        """Load data, engineer features, and train the XGBoost model."""
        df = self._load_and_preprocess(wide_csv)
        self._infer_col_groups(df)

        X, y = build_features(
            df,
            wave_height_cols=self._wave_height_cols,
            period_cols=self._period_cols,
            target_col=self.target_col,
            forecast_horizon=self.horizon,
        )
        self._feature_cols = X.columns.tolist()

        self._pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("xgb", XGBRegressor(**self.model_params)),
        ])

        if cv:
            self._cross_validate(X, y)

        self._pipeline.fit(X, y)
        return self

    def predict(self, wide_csv: str | Path) -> pd.DataFrame:
        """Return a DataFrame with date, predicted wave height, and surf_alert flag."""
        self._check_fitted()
        df = self._load_and_preprocess(wide_csv)

        X, _ = build_features(
            df,
            wave_height_cols=self._wave_height_cols,
            period_cols=self._period_cols,
            target_col=self.target_col,
            forecast_horizon=self.horizon,
        )
        X = self._align_features(X)

        preds = self._pipeline.predict(X)
        # Clamp to non-negative — wave heights can't be negative
        preds = np.clip(preds, 0, None)

        dates = df["date"].iloc[: len(X)].values
        return pd.DataFrame({
            "date": dates,
            f"predicted_wave_height_t+{self.horizon}": preds,
            "surf_alert": preds >= 3.0,
        })

    def save(self, path: str | Path) -> None:
        """Persist the fitted forecaster to disk."""
        self._check_fitted()
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> "WaveForecaster":
        """Load a previously saved forecaster."""
        obj = joblib.load(path)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected WaveForecaster, got {type(obj)}")
        return obj

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_and_preprocess(self, wide_csv: str | Path) -> pd.DataFrame:
        df = load_wide(wide_csv)
        return preprocess(df)

    def _infer_col_groups(self, df: pd.DataFrame) -> None:
        """Auto-detect wave height and period columns from the wide DataFrame."""
        self._wave_height_cols = [
            c for c in df.columns
            if ("wave_height" in c or "_wh" in c) and c != self.target_col
        ]
        self._period_cols = [
            c for c in df.columns
            if "period" in c or "_apd" in c or "_dpd" in c
        ]

    def _align_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Ensure prediction features match training feature columns."""
        missing = set(self._feature_cols) - set(X.columns)
        for col in missing:
            X[col] = 0.0
        return X[self._feature_cols]

    def _cross_validate(self, X: pd.DataFrame, y: pd.Series) -> None:
        """Time-series cross-validation — prints fold metrics."""
        tscv = TimeSeriesSplit(n_splits=5)
        maes, rmses = [], []
        for fold, (train_idx, val_idx) in enumerate(tscv.split(X), 1):
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("xgb", XGBRegressor(**self.model_params)),
            ])
            pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
            preds = pipe.predict(X.iloc[val_idx])
            mae = mean_absolute_error(y.iloc[val_idx], preds)
            rmse = root_mean_squared_error(y.iloc[val_idx], preds)
            maes.append(mae)
            rmses.append(rmse)
            print(f"  Fold {fold}: MAE={mae:.3f}m  RMSE={rmse:.3f}m")
        print(f"  CV avg  : MAE={np.mean(maes):.3f}m  RMSE={np.mean(rmses):.3f}m")

    def _check_fitted(self) -> None:
        if self._pipeline is None:
            raise RuntimeError("Model is not fitted. Call fit() first.")
