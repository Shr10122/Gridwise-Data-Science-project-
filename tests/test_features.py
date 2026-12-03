"""Tests that guard against the most common time-series bug: look-ahead leakage."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gridwise import config as C
from gridwise.data import clean_load
from gridwise.evaluate import interval_score, mape, pinball
from gridwise.features import lag_features, make_features
from gridwise.models import ConformalQuantileModel


@pytest.fixture
def synthetic():
    idx = pd.date_range("2018-01-01", periods=24 * 7 * 12, freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    h = np.arange(len(idx))
    load = 50000 + 8000 * np.sin(2 * np.pi * h / 24) + 3000 * np.sin(2 * np.pi * h / 168)
    df = pd.DataFrame({"load_mw": load + rng.normal(0, 500, len(idx))}, index=idx)
    df["temperature_2m"] = 10 + 5 * np.sin(2 * np.pi * h / 24)
    df["relative_humidity_2m"] = 70.0
    df["cloud_cover"] = 50.0
    df["wind_speed_10m"] = 10.0
    df["shortwave_radiation"] = 100.0
    return df


def test_lag_features_ignore_recent_load(synthetic):
    """Changing load inside the last MIN_LAG_HOURS must not change features at t."""
    load = synthetic["load_mw"]
    t = load.index[-1]
    base = lag_features(load).loc[t]
    tampered = load.copy()
    tampered.iloc[-C.MIN_LAG_HOURS:] *= 10  # wildly change the 'unknown' window
    after = lag_features(tampered).loc[t]
    pd.testing.assert_series_equal(base, after)


def test_feature_matrix_has_no_nans_and_aligns(synthetic):
    X, y = make_features(synthetic)
    assert not X.isna().any().any()
    assert X.index.equals(y.index)
    assert "load_mw" not in X.columns


def test_clean_load_removes_spikes():
    idx = pd.date_range("2018-01-01", periods=24 * 7 * 8, freq="h", tz="UTC")
    s = pd.Series(50000.0 + np.sin(np.arange(len(idx))) * 1000, index=idx)
    s.iloc[100] = 500000  # sensor glitch
    s.iloc[200] = -1
    out = clean_load(s)
    assert out.max() < 60000 and out.min() > 0


def test_conformal_coverage_on_iid_data():
    rng = np.random.default_rng(1)
    n = 6000
    X = pd.DataFrame({"x": rng.uniform(0, 10, n), "hour": 0, "dow": 0, "month": 1})
    y = pd.Series(3 * X["x"] + rng.normal(0, 1 + X["x"] / 5, n))
    model = ConformalQuantileModel(alpha=0.1).fit(X.iloc[:4000], y.iloc[:4000], cal_hours=1500)
    pi = model.predict_interval(X.iloc[4000:])
    yt = y.iloc[4000:]
    cov = ((yt >= pi["lower"]) & (yt <= pi["upper"])).mean()
    assert 0.86 <= cov <= 0.95


def test_metrics():
    y = np.array([100.0, 200.0])
    assert mape(y, y) == 0
    assert pinball(y, y, 0.5) == 0
    assert interval_score(y, y - 1, y + 1) == pytest.approx(2.0)
