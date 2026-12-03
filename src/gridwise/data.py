"""Download, clean and cache real load + weather data."""
from __future__ import annotations

import io
import logging
import re
import time

import numpy as np
import pandas as pd
import requests

from . import config as C

log = logging.getLogger(__name__)
SESSION = requests.Session()
SESSION.headers["User-Agent"] = "gridwise-forecaster/0.3"


def get_json(url: str, params: dict, retries: int = 6, timeout: int = 180) -> dict:
    """GET with backoff. Open-Meteo counts a multi-year request as many calls, so fetching
    several cities can hit its per-minute limit (HTTP 429): wait it out instead of failing."""
    for attempt in range(retries):
        wait = min(60.0, 5.0 * 2**attempt)
        try:
            r = SESSION.get(url, params=params, timeout=timeout)
            if r.status_code == 429 or r.status_code >= 500:
                try:
                    wait = max(wait, float(r.headers.get("Retry-After", 0)))
                except ValueError:
                    pass
                log.warning("HTTP %d from %s, retrying in %.0f s (%d/%d)",
                            r.status_code, url, wait, attempt + 1, retries)
            else:
                r.raise_for_status()
                return r.json()
        except requests.RequestException as e:  # network hiccup or other HTTP error
            log.warning("Request to %s failed (%s), retrying in %.0f s (%d/%d)", url, e, wait, attempt + 1, retries)
        if attempt + 1 < retries:
            time.sleep(wait)
    raise RuntimeError(f"Giving up on {url}")


def settlement_to_utc(dates: pd.Series, periods: pd.Series) -> pd.DatetimeIndex:
    """GB settlement date + half-hour period (1..46/48/50) -> UTC start time.

    Period 1 starts at local midnight; counting elapsed half-hours from there in UTC
    handles the 46- and 50-period clock-change days correctly.
    """
    midnight = pd.DatetimeIndex(pd.to_datetime(dates, format="%d-%b-%Y")).tz_localize(C.LOCAL_TZ)
    return midnight.tz_convert("UTC") + pd.to_timedelta((periods.to_numpy() - 1) * 30, unit="min")


def half_hourly_to_hourly(s: pd.Series) -> pd.Series:
    """Hourly mean MW; an hour counts only when both of its half-hours are present."""
    s = s[~s.index.duplicated(keep="last")].sort_index()
    hourly = s.resample("h").agg(["mean", "count"])
    return hourly["mean"].where(hourly["count"] == 2)


def load_power(refresh: bool = False) -> pd.DataFrame:
    """Hourly GB national demand (MW) from NESO Historic Demand Data, UTC-indexed."""
    cache = C.RAW_DIR / "neso_gb.parquet"
    if cache.exists() and not refresh:
        return pd.read_parquet(cache)
    resources = get_json(C.NESO_PACKAGE_URL, {"id": C.NESO_DATASET})["result"]["resources"]
    urls = {}
    for r in resources:
        m = re.fullmatch(r"Historic Demand Data (\d{4})", r["name"].strip())
        if m:
            urls[int(m.group(1))] = r["url"]
    years = range(pd.Timestamp(C.START_DATE).year, pd.Timestamp(C.END_DATE).year + 1)
    frames = []
    for y in years:
        log.info("Downloading NESO demand data %d", y)
        resp = SESSION.get(urls[y], timeout=180)
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text), usecols=["SETTLEMENT_DATE", "SETTLEMENT_PERIOD", "ND"])
        idx = settlement_to_utc(df["SETTLEMENT_DATE"], df["SETTLEMENT_PERIOD"])
        frames.append(pd.Series(df["ND"].astype(float).to_numpy(), index=idx))
    load = half_hourly_to_hourly(pd.concat(frames))
    out = load.rename("load_mw").to_frame()
    out.index.name = "timestamp"
    out = out.loc[C.START_DATE : C.END_DATE]
    C.RAW_DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cache)
    return out


def _fetch_city_weather(name: str, lat: float, lon: float) -> pd.DataFrame:
    js = get_json(
        "https://archive-api.open-meteo.com/v1/archive",
        {
            "latitude": lat,
            "longitude": lon,
            "start_date": C.START_DATE,
            "end_date": C.END_DATE,
            "hourly": ",".join(C.WEATHER_VARS),
            "timezone": "GMT",
        },
    )
    hourly = js["hourly"]
    df = pd.DataFrame(hourly)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df.set_index("time")


def load_weather(refresh: bool = False) -> pd.DataFrame:
    """Population-weighted national weather, hourly, UTC-indexed."""
    cache = C.RAW_DIR / "weather_gb.parquet"
    if cache.exists() and not refresh:
        return pd.read_parquet(cache)
    frames, weights = [], []
    for name, (lat, lon, pop) in C.CITIES.items():
        log.info("Fetching weather for %s", name)
        frames.append(_fetch_city_weather(name, lat, lon))
        weights.append(pop)
    w = np.array(weights) / sum(weights)
    weighted = sum(f * wi for f, wi in zip(frames, w))
    weighted.index.name = "timestamp"
    C.RAW_DIR.mkdir(parents=True, exist_ok=True)
    weighted.to_parquet(cache)
    return weighted


def clean_load(s: pd.Series, max_gap: int = 6) -> pd.Series:
    """Fix data-quality issues: implausible values and short gaps.

    - Values outside a robust band (median +/- 6*MAD per hour-of-week) become NaN.
    - Gaps up to `max_gap` hours are interpolated linearly in time.
    """
    s = s.copy()
    how = s.index.day_of_week * 24 + s.index.hour
    med = s.groupby(how).transform("median")
    mad = (s - med).abs().groupby(how).transform("median")
    outliers = (s - med).abs() > 6 * 1.4826 * mad
    s[outliers | (s <= 0)] = np.nan
    return s.interpolate(method="time", limit=max_gap)


def build_dataset(refresh: bool = False) -> pd.DataFrame:
    power = load_power(refresh)
    weather = load_weather(refresh)
    df = power.join(weather, how="left")
    raw_missing = df["load_mw"].isna().sum()
    df["load_mw"] = clean_load(df["load_mw"])
    log.info(
        "Rows: %d | load missing raw: %d | after cleaning: %d",
        len(df), raw_missing, df["load_mw"].isna().sum(),
    )
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(C.PROCESSED_DIR / "dataset.parquet")
    return df
