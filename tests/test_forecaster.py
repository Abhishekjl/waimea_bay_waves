"""Unit tests for the WaveForecaster pipeline."""

import numpy as np
import pandas as pd
import pytest

from waimea.data.preprocessor import impute_missing, reindex_to_daily
from waimea.features.engineer import (
    add_calendar_features,
    add_lag_features,
    add_rolling_features,
    build_features,
)
from waimea import WaveForecaster


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def sample_wide(tmp_path):
    """Minimal wide-format DataFrame written to a temp CSV."""
    dates = pd.date_range("2020-01-01", periods=200, freq="D")
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "date": dates,
        "waimea_wh": np.abs(rng.normal(2.5, 1.0, 200)),
        "buoy2_wh": np.abs(rng.normal(2.0, 0.8, 200)),
        "buoy3_apd": rng.uniform(8, 16, 200),
    })
    # Introduce some missing values
    df.loc[[10, 11, 50], "waimea_wh"] = np.nan
    csv_path = tmp_path / "wide.csv"
    df.to_csv(csv_path, index=False)
    return csv_path, df


# ---------------------------------------------------------------------------
# Preprocessor tests
# ---------------------------------------------------------------------------

def test_reindex_fills_gaps():
    dates = pd.to_datetime(["2020-01-01", "2020-01-03"])
    df = pd.DataFrame({"date": dates, "val": [1.0, 3.0]})
    out = reindex_to_daily(df)
    assert len(out) == 3
    assert pd.isna(out.loc[out["date"] == "2020-01-02", "val"].values[0])


def test_impute_short_gap():
    df = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=5), "val": [1, np.nan, np.nan, 4, 5]})
    out = impute_missing(df, max_gap=3)
    assert out["val"].isna().sum() == 0
    assert "val_missing" in out.columns


# ---------------------------------------------------------------------------
# Feature engineering tests
# ---------------------------------------------------------------------------

def test_lag_features_shape():
    df = pd.DataFrame({"val": range(20)})
    out = add_lag_features(df, ["val"], lags=[1, 2])
    assert "val_lag1" in out.columns
    assert "val_lag2" in out.columns


def test_rolling_features_shape():
    df = pd.DataFrame({"val": np.arange(20, dtype=float)})
    out = add_rolling_features(df, ["val"], windows=[3])
    assert "val_roll3_mean" in out.columns


def test_calendar_features():
    df = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=5)})
    out = add_calendar_features(df)
    assert "doy_sin" in out.columns
    assert "doy_cos" in out.columns


def test_build_features_no_leakage():
    """Feature matrix must not contain raw target values (no data leakage)."""
    dates = pd.date_range("2020-01-01", periods=100)
    rng = np.random.default_rng(1)
    df = pd.DataFrame({
        "date": dates,
        "target": rng.normal(2.5, 1.0, 100),
        "other_wh": rng.normal(2.0, 0.8, 100),
    })
    X, _ = build_features(df, wave_height_cols=["other_wh"], period_cols=[], target_col="target")
    assert "target" not in X.columns


# ---------------------------------------------------------------------------
# WaveForecaster integration test
# ---------------------------------------------------------------------------

def test_forecaster_fit_predict(sample_wide):
    csv_path, _ = sample_wide
    fc = WaveForecaster(target_col="waimea_wh", horizon=1)
    fc.fit(csv_path, cv=False)
    preds = fc.predict(csv_path)
    assert "predicted_wave_height_t+1" in preds.columns
    assert "surf_alert" in preds.columns
    assert len(preds) > 0
    assert (preds["predicted_wave_height_t+1"] >= 0).all()


def test_forecaster_save_load(sample_wide, tmp_path):
    csv_path, _ = sample_wide
    model_path = tmp_path / "model.joblib"
    fc = WaveForecaster(target_col="waimea_wh", horizon=1)
    fc.fit(csv_path, cv=False)
    fc.save(model_path)

    fc2 = WaveForecaster.load(model_path)
    preds = fc2.predict(csv_path)
    assert len(preds) > 0


def test_predict_before_fit_raises():
    fc = WaveForecaster(target_col="waimea_wh")
    with pytest.raises(RuntimeError, match="not fitted"):
        fc.predict("any.csv")
