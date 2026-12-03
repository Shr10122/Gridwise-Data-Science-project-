"""API contract tests against a temporary forecast directory."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gridwise import config as C  # noqa: E402
from gridwise.live import local_day_index  # noqa: E402
from service.api import app  # noqa: E402


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "FORECAST_DIR", tmp_path)
    (tmp_path / "daily").mkdir()
    idx = local_day_index(pd.Timestamp("2026-12-04").date())
    df = pd.DataFrame({
        "timestamp_utc": idx, "timestamp_local": idx.tz_convert(C.LOCAL_TZ).strftime("%Y-%m-%d %H:%M"),
        "target_date": "2026-12-04", "forecast_mw": range(50000, 50024),
        "lower_mw": 49000.0, "upper_mw": 52000.0, "issued_at_utc": "2026-12-03T10:15:00+00:00",
        "backfill": False,
    })
    df.to_csv(tmp_path / "latest.csv", index=False)
    df.to_csv(tmp_path / "daily" / "2026-12-04.csv", index=False)
    (tmp_path / "status.json").write_text(json.dumps({
        "target_date": "2026-12-04", "issued_at_utc": "2026-12-03T10:15:00+00:00",
        "model": {"holdout_MAPE_%": 2.5}, "live_accuracy": {}}))
    return TestClient(app)


def test_latest(client):
    r = client.get("/forecast/latest")
    assert r.status_code == 200
    body = r.json()
    assert body["target_date"] == "2026-12-04"
    assert len(body["hours"]) == 24
    assert body["peak_mw"] == 50023


def test_by_date_and_missing(client):
    assert client.get("/forecast/2026-12-04").status_code == 200
    assert client.get("/forecast/2020-01-01").status_code == 404
    assert client.get("/forecasts").json() == {"dates": ["2026-12-04"]}


def test_health_and_accuracy(client):
    assert client.get("/health").json()["latest_target_date"] == "2026-12-04"
    assert client.get("/accuracy").status_code == 200


def test_dst_days_have_23_and_25_hours():
    assert len(local_day_index(pd.Timestamp("2026-03-29").date())) == 23
    assert len(local_day_index(pd.Timestamp("2026-10-25").date())) == 25
