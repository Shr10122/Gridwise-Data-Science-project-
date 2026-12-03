"""Live daily forecasting service.

Every run:
  1. pulls fresh GB national demand (Elexon BMRS, half-hourly -> hourly) and weather
     (Open-Meteo archive for history, Open-Meteo forecast for recent + next days),
  2. retrains LightGBM + conformalized quantile models on data since LIVE_TRAIN_START,
  3. forecasts the next local calendar day (24 h, with 90 % interval),
  4. scores all earlier forecasts whose actuals are now known.
"""
from __future__ import annotations

import json
import logging
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
from . import config as C
from .data import clean_load, get_json, half_hourly_to_hourly
from .evaluate import interval_score, mape, mae
from .features import build_features, make_features
from .models import ConformalQuantileModel, LGBMPoint

log = logging.getLogger(__name__)
_get = get_json


# ---------------------------------------------------------------- data fetching


def _fetch_load_range(start: date, end: date) -> pd.Series:
    """GB national demand (Elexon INDO) for settlement dates start..end inclusive, hourly MW.

    INDO is half-hourly; an hour is only kept when both of its half-hours are published,
    so a half-finished latest hour never enters the data.
    """
    js = _get(C.ELEXON_DEMAND_URL, {"settlementDateFrom": str(start), "settlementDateTo": str(end),
                                    "format": "json"})
    rows = js.get("data", [])
    if not rows:
        return pd.Series(dtype=float)
    df = pd.DataFrame(rows)
    s = pd.Series(df["initialDemandOutturn"].astype(float).to_numpy(),
                  index=pd.to_datetime(df["startTime"], utc=True))
    return half_hourly_to_hourly(s)


def fetch_live_load(start: str = C.LIVE_TRAIN_START) -> pd.Series:
    """Hourly GB national demand from `start` until now. Settled history is cached on disk."""
    C.LIVE_DIR.mkdir(parents=True, exist_ok=True)
    cache = C.LIVE_DIR / "load_hist_gb.parquet"
    today = pd.Timestamp.now(tz="UTC").normalize()
    cutoff = today - pd.Timedelta(days=10)  # older data won't be revised anymore

    hist = pd.read_parquet(cache)["load_mw"] if cache.exists() else pd.Series(dtype=float)
    cur = pd.Timestamp(start).date() if hist.empty else hist.index.max().date()
    chunks = []
    while cur < cutoff.date():  # the API serves at most 28 settlement days per call
        nxt = min(cur + timedelta(days=C.ELEXON_MAX_DAYS - 1), cutoff.date())
        log.info("Fetching load %s -> %s", cur, nxt)
        chunks.append(_fetch_load_range(cur, nxt))
        cur = nxt + timedelta(days=1)
    if chunks:
        hist = pd.concat([hist, *chunks])
        hist = hist[~hist.index.duplicated(keep="last")].sort_index()
        hist = hist[hist.index < cutoff]
        hist.to_frame("load_mw").to_parquet(cache)

    recent = _fetch_load_range(cutoff.date(), (today + pd.Timedelta(days=1)).date())
    s = pd.concat([hist, recent])
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s[s.index >= pd.Timestamp(start, tz="UTC")].rename("load_mw")


def _weather_call(url: str, params: dict) -> pd.DataFrame:
    frames, weights = [], []
    for name, (lat, lon, pop) in C.CITIES.items():
        js = _get(url, {"latitude": lat, "longitude": lon, "hourly": ",".join(C.WEATHER_VARS),
                        "timezone": "GMT", **params})
        df = pd.DataFrame(js["hourly"])
        df["time"] = pd.to_datetime(df["time"], utc=True)
        frames.append(df.set_index("time"))
        weights.append(pop)
    w = np.array(weights) / sum(weights)
    out = sum(f * wi for f, wi in zip(frames, w))
    out.index.name = "timestamp"
    return out


def fetch_live_weather(start: str = C.LIVE_TRAIN_START, forecast_days: int = 3) -> pd.DataFrame:
    """Observed weather (archive) for history + NWP forecast for the last week and next days."""
    C.LIVE_DIR.mkdir(parents=True, exist_ok=True)
    cache = C.LIVE_DIR / "weather_hist_gb.parquet"
    archive_end = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=8)).normalize()

    hist = pd.read_parquet(cache) if cache.exists() else None
    fetch_from = pd.Timestamp(start, tz="UTC") if hist is None else hist.index.max() + pd.Timedelta(hours=1)
    if fetch_from < archive_end:
        log.info("Fetching archive weather %s -> %s", fetch_from.date(), archive_end.date())
        new = _weather_call("https://archive-api.open-meteo.com/v1/archive",
                            {"start_date": fetch_from.strftime("%Y-%m-%d"),
                             "end_date": archive_end.strftime("%Y-%m-%d")})
        hist = new if hist is None else pd.concat([hist, new])
        hist = hist[~hist.index.duplicated(keep="last")].sort_index().dropna(how="all")
        hist.to_parquet(cache)

    log.info("Fetching weather forecast (+%d days)", forecast_days)
    fc = _weather_call("https://api.open-meteo.com/v1/forecast",
                       {"past_days": 10, "forecast_days": forecast_days})
    out = pd.concat([hist, fc])
    return out[~out.index.duplicated(keep="last")].sort_index()


# ---------------------------------------------------------------- core job
def next_local_day(now: datetime | None = None) -> date:
    now = now or datetime.now(timezone.utc)
    return (pd.Timestamp(now).tz_convert(C.LOCAL_TZ) + pd.Timedelta(days=1)).date()


def local_day_index(day: date) -> pd.DatetimeIndex:
    """Hourly UTC timestamps covering one local day (23/24/25 h around DST)."""
    start = pd.Timestamp(day, tz=C.LOCAL_TZ)
    end = pd.Timestamp(day + timedelta(days=1), tz=C.LOCAL_TZ)
    return pd.date_range(start, end, freq="h", inclusive="left").tz_convert("UTC")


def build_live_frame(load: pd.Series, weather: pd.DataFrame, horizon_end: pd.Timestamp) -> pd.DataFrame:
    idx = pd.date_range(load.index.min(), horizon_end, freq="h", tz="UTC")
    df = pd.DataFrame(index=idx)
    df["load_mw"] = load.reindex(idx)
    df = df.join(weather[C.WEATHER_VARS].reindex(idx).interpolate(limit=6))
    return df


def train_models(X: pd.DataFrame, y: pd.Series) -> tuple[LGBMPoint, ConformalQuantileModel, dict]:
    """Fit on everything; report accuracy from a holdout fit on the last LIVE_HOLDOUT_DAYS."""
    hold = C.LIVE_HOLDOUT_DAYS * 24
    gap = C.MIN_LAG_HOURS
    point_eval = LGBMPoint().fit(X.iloc[: -(hold + gap)], y.iloc[: -(hold + gap)])
    yh, ph = y.iloc[-hold:].to_numpy(), point_eval.predict(X.iloc[-hold:])
    stats = {"holdout_days": C.LIVE_HOLDOUT_DAYS, "holdout_MAPE_%": mape(yh, ph), "holdout_MAE_MW": mae(yh, ph),
             "train_rows": int(len(X)), "train_start": str(X.index.min()), "train_end": str(X.index.max())}
    point = LGBMPoint().fit(X, y)
    cqr = ConformalQuantileModel(alpha=0.10).fit(X, y, cal_hours=C.CALIBRATION_WEEKS * 168)
    return point, cqr, stats


def score_history() -> dict:
    """Compare every past forecast with the actual load that has since been observed."""
    hist_path = C.FORECAST_DIR / "history.csv"
    actual_path = C.FORECAST_DIR / "actuals.csv"
    if not hist_path.exists() or not actual_path.exists():
        return {}
    fc = pd.read_csv(hist_path, parse_dates=["timestamp_utc"])
    act = pd.read_csv(actual_path, parse_dates=["timestamp_utc"])
    m = fc.merge(act, on="timestamp_utc", how="inner").dropna(subset=["actual_mw"])
    if m.empty:
        return {}
    y = m["actual_mw"].to_numpy()
    daily = (m.assign(ape=np.abs(m["forecast_mw"] - m["actual_mw"]) / m["actual_mw"] * 100)
               .groupby("target_date")["ape"].mean().round(3))
    return {
        "days_scored": int(m["target_date"].nunique()),
        "live_MAPE_%": mape(y, m["forecast_mw"].to_numpy()),
        "live_MAE_MW": mae(y, m["forecast_mw"].to_numpy()),
        "live_interval_coverage_%": float(np.mean((y >= m["lower_mw"]) & (y <= m["upper_mw"])) * 100),
        "live_winkler": interval_score(y, m["lower_mw"].to_numpy(), m["upper_mw"].to_numpy()),
        "daily_MAPE_%": daily.to_dict(),
    }


def run_daily(target: date | None = None) -> pd.DataFrame:
    """The full daily job. Returns the new forecast and writes everything to forecasts/.

    For a past `target` (backfill), all load data after 12:00 local on the day before is
    hidden, reproducing what the service would have known at issue time. Backfilled rows
    are flagged because they use observed rather than forecast weather.
    """
    target = target or next_local_day()
    target_idx = local_day_index(target)
    issue_time = pd.Timestamp(target - timedelta(days=1), tz=C.LOCAL_TZ) + pd.Timedelta(hours=12)
    backfill = bool(issue_time < pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=12))
    issued = (issue_time.tz_convert("UTC") if backfill else pd.Timestamp.now(tz="UTC")).floor("s")

    raw = fetch_live_load()
    load = clean_load(raw).where(raw.notna())  # drop glitches, never invent the newest hours
    if backfill:
        load = load.loc[: issue_time.tz_convert("UTC")]
    weather = fetch_live_weather()
    last_obs = load.dropna().index.max()
    staleness_h = (target_idx[0] - last_obs) / pd.Timedelta(hours=1)
    log.info("Latest load observation %s (%.0f h before target day)", last_obs, staleness_h)
    if staleness_h > C.MIN_LAG_HOURS:
        log.warning("Load data is stale: forecast uses forward-filled lags")
    if weather.reindex(target_idx).isna().any().any():
        raise RuntimeError("Weather forecast does not cover the target day")

    df = build_live_frame(load, weather, target_idx[-1])
    X_all = build_features(df)
    X, y = make_features(df.loc[:last_obs])
    point, cqr, stats = train_models(X, y)

    X_t = X_all.loc[target_idx]
    if X_t.isna().any().any():
        raise RuntimeError(f"Missing features for target day: {X_t.columns[X_t.isna().any()].tolist()}")
    pi = cqr.predict_interval(X_t)
    out = pd.DataFrame({
        "timestamp_utc": target_idx,
        "timestamp_local": target_idx.tz_convert(C.LOCAL_TZ).strftime("%Y-%m-%d %H:%M"),
        "target_date": str(target),
        "forecast_mw": point.predict(X_t).round(1),
        "lower_mw": pi["lower"].to_numpy().round(1),
        "upper_mw": pi["upper"].to_numpy().round(1),
        "issued_at_utc": issued.isoformat(),
        "backfill": backfill,
    })

    # ---- persist
    C.FORECAST_DIR.mkdir(parents=True, exist_ok=True)
    (C.FORECAST_DIR / "daily").mkdir(exist_ok=True)
    out.to_csv(C.FORECAST_DIR / "daily" / f"{target}.csv", index=False)
    latest = C.FORECAST_DIR / "latest.csv"
    is_latest = not latest.exists() or str(target) >= str(pd.read_csv(latest)["target_date"].iloc[0])
    if is_latest:
        out.to_csv(latest, index=False)

    hist_path = C.FORECAST_DIR / "history.csv"
    hist = pd.read_csv(hist_path) if hist_path.exists() else pd.DataFrame(columns=out.columns)
    hist = pd.concat([hist[hist["target_date"] != str(target)], out.astype({"timestamp_utc": str})])
    hist.sort_values("timestamp_utc").to_csv(hist_path, index=False)

    # actuals for the last 60 days (for scoring + dashboard)
    recent = raw.loc[pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=60):].dropna().round(1)
    pd.DataFrame({"timestamp_utc": recent.index, "actual_mw": recent.values}).to_csv(
        C.FORECAST_DIR / "actuals.csv", index=False)

    status = {
        "target_date": str(target), "issued_at_utc": issued.isoformat(),
        "last_load_observation_utc": str(last_obs), "model": stats, "live_accuracy": score_history(),
        "peak_forecast_mw": float(out["forecast_mw"].max()),
        "peak_hour_local": out.loc[out["forecast_mw"].idxmax(), "timestamp_local"],
    }
    if is_latest:
        (C.FORECAST_DIR / "status.json").write_text(json.dumps(status, indent=2))
    log.info("Forecast for %s written. Peak %.1f GW at %s | holdout MAPE %.2f%%", target,
             status["peak_forecast_mw"] / 1e3, status["peak_hour_local"], stats["holdout_MAPE_%"])
    return out
