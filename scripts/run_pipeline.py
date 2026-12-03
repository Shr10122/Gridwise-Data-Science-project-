"""End-to-end GridWise pipeline: data -> features -> backtest -> reports.

Usage:  python scripts/run_pipeline.py [--refresh]
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gridwise import config as C
from gridwise.data import build_dataset
from gridwise.evaluate import backtest, mape, summarize
from gridwise.features import make_features
from gridwise.models import LGBMPoint

log = logging.getLogger("gridwise")

# Reference palette (validated, colorblind-safe adjacent order)
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COLORS = {"actual": INK, "lightgbm": "#257de0", "seasonal_naive": "#f47230", "ridge": "#00b894"}
LABELS = {"actual": "Actual", "lightgbm": "LightGBM", "seasonal_naive": "Seasonal naive", "ridge": "Ridge"}
BAND = "#b6d5f8"

plt.rcParams.update({
    "font.family": ["Segoe UI"], "font.size": 10,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titleweight": "semibold", "axes.titlesize": 12, "axes.titlepad": 26, "axes.titlelocation": "left",
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2, "legend.frameon": False, "figure.dpi": 130, "savefig.bbox": "tight",
})


def weather_noise_experiment(X, y, sigma=1.5, start="2019-07-01", seed=0):
    """Replace 'perfect' observed weather with a noisy proxy for a NWP forecast.

    Trains on observed weather (as a real system would, using analysis data) and
    tests on temperature + N(0, sigma^2) noise, re-deriving dependent features.
    """
    rng = np.random.default_rng(seed)
    gap = pd.Timedelta(hours=C.MIN_LAG_HOURS)
    t0 = pd.Timestamp(start, tz="UTC")
    train, test = X.index < t0 - gap, X.index >= t0
    model = LGBMPoint().fit(X[train], y[train])
    Xte = X[test].copy()
    clean = mape(y[test], model.predict(Xte))
    e = pd.Series(rng.normal(0, sigma, len(Xte)), index=Xte.index)
    Xte["temp"] += e
    Xte["hdh"] = (15.5 - Xte["temp"]).clip(lower=0)
    Xte["cdh"] = (Xte["temp"] - 22.0).clip(lower=0)
    Xte["temp_24h_mean"] += e.rolling(24, min_periods=1).mean()
    Xte["temp_72h_mean"] += e.rolling(72, min_periods=1).mean()
    noisy = mape(y[test], model.predict(Xte))
    return {"sigma_C": sigma, "MAPE_observed_weather_%": clean, "MAPE_noisy_weather_%": noisy}


def gw(x):
    return x / 1000  # MW -> GW for readability


def plot_forecast_week(preds, path):
    wk = preds.loc["2019-12-02":"2019-12-08"]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.fill_between(wk.index, gw(wk["lower"]), gw(wk["upper"]), color=BAND, lw=0, label="90% interval (CQR)")
    ax.plot(wk.index, gw(wk["actual"]), color=COLORS["actual"], label="Actual")
    ax.plot(wk.index, gw(wk["lightgbm"]), color=COLORS["lightgbm"], ls="--", label="LightGBM forecast")
    ax.set_title("Day-ahead forecast vs actual demand — Great Britain, 2–8 Dec 2019")
    ax.set_ylabel("Load (GW)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=3, fontsize=9)
    fig.savefig(path); plt.close(fig)


def plot_error_by_hour(preds, path):
    local_hour = preds.index.tz_convert(C.LOCAL_TZ).hour
    fig, ax = plt.subplots(figsize=(10, 4))
    for m in ("seasonal_naive", "ridge", "lightgbm"):
        err = gw((preds[m] - preds["actual"]).abs()).groupby(local_hour).mean()
        ax.plot(err.index, err.values, color=COLORS[m], label=LABELS[m])
        ax.annotate(LABELS[m], (23, err.iloc[-1]), xytext=(6, 0), textcoords="offset points",
                    color=INK2, va="center", fontsize=9)
    ax.set_xlim(0, 26.5); ax.set_ylim(bottom=0)
    ax.set_title("Mean absolute error by hour of day (local time)")
    ax.set_xlabel("Hour"); ax.set_ylabel("MAE (GW)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=3, fontsize=9)
    fig.savefig(path); plt.close(fig)


def plot_covid(preds, path):
    d = preds.loc["2020-01-01":].resample("D").mean()
    resid = (d["actual"] - d["lightgbm"]) / d["lightgbm"] * 100
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axvspan(pd.Timestamp(C.COVID_LOCKDOWN[0]), pd.Timestamp(C.COVID_LOCKDOWN[1]), color="#efefef", lw=0)
    ax.text(pd.Timestamp("2020-03-25"), resid.max() * 0.9, "Lockdown", color=INK2, fontsize=9)
    ax.axhline(0, color=AXIS, lw=1)
    ax.plot(resid.index.tz_localize(None), resid.values, color=COLORS["lightgbm"])
    ax.set_title("Daily forecast bias in 2020: (actual − forecast) / forecast")
    ax.set_ylabel("Bias (%)")
    fig.savefig(path); plt.close(fig)


def plot_shap(shap_df, path, top=15):
    imp = shap_df.abs().mean().sort_values().tail(top)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(imp.index, gw(imp.values), color=COLORS["lightgbm"], height=0.6)
    ax.grid(axis="y", visible=False)
    ax.set_title("What drives the forecast: mean |SHAP| (last backtest fold)")
    ax.set_xlabel("Mean absolute contribution (GW)")
    fig.savefig(path); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="re-download raw data")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    df = build_dataset(refresh=args.refresh)
    X, y = make_features(df)
    log.info("Feature matrix: %s", X.shape)

    preds, model, X_last = backtest(X, y)
    metrics = summarize(preds)
    metrics["weather_robustness"] = weather_noise_experiment(X, y)
    metrics["meta"] = {
        "rows": int(len(X)), "features": list(X.columns),
        "test_period": [str(preds.index.min()), str(preds.index.max())],
    }

    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(C.REPORTS_DIR / "backtest_predictions.parquet")
    (C.REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    shap_df = model.shap_values(X_last)
    shap_df.abs().mean().sort_values(ascending=False).to_frame("mean_abs_shap_mw").to_csv(
        C.REPORTS_DIR / "shap_importance.csv")

    plot_forecast_week(preds, C.FIGURES_DIR / "forecast_week.png")
    plot_error_by_hour(preds, C.FIGURES_DIR / "error_by_hour.png")
    plot_covid(preds, C.FIGURES_DIR / "covid_bias.png")
    plot_shap(shap_df, C.FIGURES_DIR / "shap_importance.png")

    ex = metrics["excl_covid"]
    print("\n=== Backtest (excl. COVID lockdown) ===")
    for m in ("seasonal_naive", "ridge", "lightgbm", "median"):
        print(f"{m:15s} MAPE {ex[m]['MAPE_%']:5.2f}%  MAE {ex[m]['MAE_MW']:7.0f} MW")
    print("90% interval:", {k: round(v, 1) for k, v in ex["interval_90"].items()})
    print("Lockdown LightGBM MAPE:", round(metrics["covid_lockdown"]["lightgbm"]["MAPE_%"], 2))
    print("Weather robustness:", metrics["weather_robustness"])


if __name__ == "__main__":
    main()
