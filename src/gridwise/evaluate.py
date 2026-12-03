"""Rolling-origin backtesting and metrics."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import config as C
from .models import ConformalQuantileModel, LGBMPoint, RidgeBaseline, SeasonalNaive

log = logging.getLogger(__name__)


def mape(y, p):
    return float(np.mean(np.abs((y - p) / y)) * 100)


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def pinball(y, q_pred, q):
    d = y - q_pred
    return float(np.mean(np.maximum(q * d, (q - 1) * d)))


def interval_score(y, lo, hi, alpha=0.10):
    """Winkler score: width + penalty for misses (lower is better)."""
    width = hi - lo
    pen = (2 / alpha) * ((lo - y) * (y < lo) + (y - hi) * (y > hi))
    return float(np.mean(width + pen))


def point_metrics(y, p) -> dict:
    return {"MAPE_%": mape(y, p), "MAE_MW": mae(y, p), "RMSE_MW": rmse(y, p)}


def backtest(X: pd.DataFrame, y: pd.Series, start: str = C.BACKTEST_START):
    """Expanding-window backtest, retraining at the start of every month.

    A gap of MIN_LAG_HOURS between train end and test start mimics the day-ahead
    information set; nothing from the test month is ever seen during training.
    """
    tz_start = pd.Timestamp(start, tz="UTC")
    months = pd.date_range(tz_start, X.index.max(), freq="MS", tz="UTC")
    out, last_point_model, last_X_test = [], None, None
    cal_hours = C.CALIBRATION_WEEKS * 168
    gap = pd.Timedelta(hours=C.MIN_LAG_HOURS)

    for i, m_start in enumerate(months):
        m_end = months[i + 1] if i + 1 < len(months) else X.index.max() + pd.Timedelta(hours=1)
        train = X.index < (m_start - gap)
        test = (X.index >= m_start) & (X.index < m_end)
        if test.sum() == 0:
            continue
        Xtr, ytr, Xte, yte = X[train], y[train], X[test], y[test]

        preds = pd.DataFrame({"actual": yte})
        for model in (SeasonalNaive(), RidgeBaseline(), LGBMPoint()):
            preds[model.name] = model.fit(Xtr, ytr).predict(Xte)
            if isinstance(model, LGBMPoint):
                last_point_model, last_X_test = model, Xte
        cqr = ConformalQuantileModel(alpha=0.10).fit(Xtr, ytr, cal_hours)
        preds = preds.join(cqr.predict_interval(Xte))
        out.append(preds)
        log.info(
            "Fold %s | train=%d test=%d | LGBM MAPE=%.2f%%",
            m_start.strftime("%Y-%m"), len(Xtr), len(Xte), mape(yte, preds["lightgbm"]),
        )
    return pd.concat(out), last_point_model, last_X_test


def summarize(preds: pd.DataFrame) -> dict:
    y = preds["actual"].to_numpy()
    covid = preds.index.tz_convert(C.LOCAL_TZ).normalize().isin(
        pd.date_range(*C.COVID_LOCKDOWN, tz=C.LOCAL_TZ)
    )
    segments = {"overall": np.ones(len(preds), bool), "covid_lockdown": covid, "excl_covid": ~covid}
    res = {}
    for seg, mask in segments.items():
        yy = y[mask]
        res[seg] = {
            m: point_metrics(yy, preds[m].to_numpy()[mask])
            for m in ("seasonal_naive", "ridge", "lightgbm", "median")
        }
        lo, hi = preds["lower"].to_numpy()[mask], preds["upper"].to_numpy()[mask]
        res[seg]["interval_90"] = {
            "coverage_%": float(np.mean((yy >= lo) & (yy <= hi)) * 100),
            "mean_width_MW": float(np.mean(hi - lo)),
            "winkler": interval_score(yy, lo, hi),
        }
    base = res["excl_covid"]["seasonal_naive"]["MAE_MW"]
    res["skill_vs_naive_%"] = {
        m: (1 - res["excl_covid"][m]["MAE_MW"] / base) * 100 for m in ("ridge", "lightgbm")
    }
    return res
