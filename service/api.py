"""GridWise forecast API.

Run locally:   uvicorn service.api:app --reload
Docs:          http://localhost:8000/docs
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gridwise import __version__, config as C  # noqa: E402

app = FastAPI(
    title="GridWise Forecast API",
    version=__version__,
    description="Day-ahead hourly electricity demand forecasts for Great Britain with 90% prediction intervals.",
)


class HourlyForecast(BaseModel):
    timestamp_utc: str
    timestamp_local: str
    forecast_mw: float
    lower_mw: float
    upper_mw: float


class DayForecast(BaseModel):
    target_date: str
    issued_at_utc: str
    backfill: bool
    unit: str = "MW"
    interval: str = "90% conformal prediction interval"
    peak_mw: float
    peak_hour_local: str
    hours: list[HourlyForecast]


def _read_day(path: Path) -> DayForecast:
    df = pd.read_csv(path)
    peak = df.loc[df["forecast_mw"].idxmax()]
    return DayForecast(
        target_date=str(df["target_date"].iloc[0]),
        issued_at_utc=str(df["issued_at_utc"].iloc[0]),
        backfill=bool(df.get("backfill", pd.Series([False])).iloc[0]),
        peak_mw=float(peak["forecast_mw"]),
        peak_hour_local=str(peak["timestamp_local"]),
        hours=df[list(HourlyForecast.model_fields)].astype({"timestamp_utc": str}).to_dict("records"),
    )


@app.get("/health")
def health():
    status_file = C.FORECAST_DIR / "status.json"
    if not status_file.exists():
        return {"status": "no_forecast_yet"}
    s = json.loads(status_file.read_text())
    issued = pd.Timestamp(s["issued_at_utc"])
    age_h = (pd.Timestamp.now(tz="UTC") - issued) / pd.Timedelta(hours=1)
    return {"status": "ok" if age_h < 30 else "stale", "latest_target_date": s["target_date"],
            "forecast_age_hours": round(age_h, 1), "version": __version__}


@app.get("/forecast/latest", response_model=DayForecast)
def latest():
    path = C.FORECAST_DIR / "latest.csv"
    if not path.exists():
        raise HTTPException(404, "No forecast has been produced yet. Run scripts/daily_forecast.py.")
    return _read_day(path)


@app.get("/forecast/{target_date}", response_model=DayForecast)
def by_date(target_date: date):
    path = C.FORECAST_DIR / "daily" / f"{target_date}.csv"
    if not path.exists():
        raise HTTPException(404, f"No forecast for {target_date}")
    return _read_day(path)


@app.get("/forecasts")
def available(limit: int = Query(30, ge=1, le=365)):
    files = sorted((C.FORECAST_DIR / "daily").glob("*.csv"), reverse=True)[:limit]
    return {"dates": [f.stem for f in files]}


@app.get("/accuracy")
def accuracy():
    """Live track record: past forecasts scored against observed load."""
    status_file = C.FORECAST_DIR / "status.json"
    if not status_file.exists():
        raise HTTPException(404, "No status yet")
    s = json.loads(status_file.read_text())
    return {"live": s.get("live_accuracy", {}), "model_holdout": s.get("model", {})}
