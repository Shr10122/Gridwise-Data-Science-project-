"""Leakage-safe feature engineering for day-ahead load forecasting.

Every load-derived feature uses information at least `MIN_LAG_HOURS` old, so a
feature row for hour t can be computed at forecast issue time (12:00, D-1).
"""
from __future__ import annotations

import holidays
import numpy as np
import pandas as pd

from . import config as C

TARGET = "load_mw"


# Population (millions) of the three GB nations, used to weight nation-specific bank holidays
NATION_POP = {"ENG": 57.1, "SCT": 5.5, "WLS": 3.2}


def regional_holiday_share(dates: pd.Series) -> pd.Series:
    """Share of GB's population on a bank holiday.

    England & Wales and Scotland follow different calendars (e.g. Scotland has 2 January
    and the first Monday of August but not Easter Monday), so a binary flag misses part
    of the effect.
    """
    years = range(min(dates).year, max(dates).year + 1)
    total = sum(NATION_POP.values())
    share: dict = {}
    for nation, pop in NATION_POP.items():
        for d in holidays.UnitedKingdom(subdiv=nation, years=years):
            share[d] = share.get(d, 0.0) + pop / total
    return dates.map(lambda d: share.get(d, 0.0))


def calendar_features(idx: pd.DatetimeIndex) -> pd.DataFrame:
    local = idx.tz_convert(C.LOCAL_TZ)
    years = range(local.year.min(), local.year.max() + 1)
    # England & Wales calendar (~90 % of GB demand); Scotland enters via holiday_pop_share
    uk_hols = holidays.UnitedKingdom(subdiv="ENG", years=years)
    dates = pd.Series(local.date, index=idx)
    is_hol = dates.map(lambda d: d in uk_hols).astype(int)

    f = pd.DataFrame(index=idx)
    f["hour"] = local.hour
    f["dow"] = local.day_of_week
    f["month"] = local.month
    f["is_weekend"] = (local.day_of_week >= 5).astype(int)
    f["is_holiday"] = is_hol.values
    # Bridge day: a working day squeezed between a holiday and a weekend
    prev_hol = dates.map(lambda d: (d - pd.Timedelta(days=1)) in uk_hols).values
    next_hol = dates.map(lambda d: (d + pd.Timedelta(days=1)) in uk_hols).values
    f["is_bridge"] = (
        ((local.day_of_week == 4) & prev_hol) | ((local.day_of_week == 0) & next_hol)
    ).astype(int)
    f["holiday_pop_share"] = regional_holiday_share(dates).values
    f["xmas_period"] = (
        ((local.month == 12) & (local.day >= 24)) | ((local.month == 1) & (local.day <= 6))
    ).astype(int)
    doy = local.day_of_year
    f["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    f["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    f["hour_sin"] = np.sin(2 * np.pi * local.hour / 24)
    f["hour_cos"] = np.cos(2 * np.pi * local.hour / 24)
    f["is_dst"] = np.array([bool(t.dst()) for t in local]).astype(int)
    return f


def weather_features(df: pd.DataFrame) -> pd.DataFrame:
    """Weather features. In production these come from a NWP forecast (see README)."""
    f = pd.DataFrame(index=df.index)
    t = df["temperature_2m"]
    f["temp"] = t
    f["hdh"] = (15.5 - t).clip(lower=0)  # heating degree-hours
    f["cdh"] = (t - 22.0).clip(lower=0)  # cooling degree-hours
    f["temp_24h_mean"] = t.rolling(24, min_periods=1).mean()  # thermal inertia
    f["temp_72h_mean"] = t.rolling(72, min_periods=1).mean()
    f["humidity"] = df["relative_humidity_2m"]
    f["cloud"] = df["cloud_cover"]
    f["wind"] = df["wind_speed_10m"]
    f["radiation"] = df["shortwave_radiation"]
    return f


def lag_features(load: pd.Series, min_lag: int = C.MIN_LAG_HOURS) -> pd.DataFrame:
    f = pd.DataFrame(index=load.index)
    for lag in (min_lag, 72, 168, 336):
        assert lag >= min_lag
        f[f"lag_{lag}"] = load.shift(lag)
    # Same hour, mean over previous 4 weeks
    f["same_hour_4w_mean"] = pd.concat([load.shift(168 * k) for k in range(1, 5)], axis=1).mean(axis=1)
    known = load.shift(min_lag)
    f["roll_24_mean"] = known.rolling(24).mean()
    f["roll_168_mean"] = known.rolling(168).mean()
    f["roll_168_std"] = known.rolling(168).std()
    return f


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Feature matrix for every row of `df`, including future rows with unknown load."""
    # Forward-fill (strictly causal) so a short outage doesn't wipe out weeks of lag rows.
    return pd.concat(
        [calendar_features(df.index), weather_features(df), lag_features(df[TARGET].ffill())],
        axis=1,
    )


def make_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Training matrix: rows where both all features and the target are known."""
    X = build_features(df)
    y = df[TARGET]
    mask = X.notna().all(axis=1) & y.notna()
    return X[mask], y[mask]


CATEGORICAL = ["hour", "dow", "month"]
