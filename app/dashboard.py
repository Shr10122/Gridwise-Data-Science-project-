"""GridWise interactive dashboard.  Run:  streamlit run app/dashboard.py"""
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gridwise import config as C  # noqa: E402

INK, BLUE, ORANGE, AQUA = "#191919", "#257de0", "#f47230", "#00b894"
BAND = "rgba(37,125,224,0.22)"
LABELS = {"seasonal_naive": "Seasonal naive", "ridge": "Ridge", "lightgbm": "LightGBM", "median": "LightGBM (median)"}
LAYOUT = dict(hovermode="x unified", template="plotly_white", yaxis_title="Load (GW)",
              legend=dict(orientation="h", y=1.1, x=0), margin=dict(t=40, l=10, r=10, b=10))

st.set_page_config(page_title="GridWise", page_icon="⚡", layout="wide")


def band_traces(fig, x, lo, hi, name="90% interval"):
    fig.add_trace(go.Scatter(x=x, y=hi / 1e3, line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=lo / 1e3, fill="tonexty", fillcolor=BAND, line=dict(width=0),
                             name=name, hovertemplate="%{y:.1f} GW"))


def line(fig, x, y, name, color, dash=None):
    fig.add_trace(go.Scatter(x=x, y=y / 1e3, name=name, line=dict(color=color, width=2, dash=dash),
                             hovertemplate="%{y:.1f} GW"))


# ---------------------------------------------------------------- data loading
@st.cache_data(ttl=600)
def load_live():
    d = C.FORECAST_DIR
    if not (d / "latest.csv").exists():
        return None
    latest = pd.read_csv(d / "latest.csv", parse_dates=["timestamp_utc"])
    hist = pd.read_csv(d / "history.csv", parse_dates=["timestamp_utc"])
    act = pd.read_csv(d / "actuals.csv", parse_dates=["timestamp_utc"])
    status = json.loads((d / "status.json").read_text())
    for df in (latest, hist, act):
        df["t"] = df["timestamp_utc"].dt.tz_convert(C.LOCAL_TZ)
    return latest, hist, act, status


@st.cache_data
def load_backtest():
    preds = pd.read_parquet(C.REPORTS_DIR / "backtest_predictions.parquet")
    preds.index = preds.index.tz_convert(C.LOCAL_TZ)
    metrics = json.loads((C.REPORTS_DIR / "metrics.json").read_text())
    shap = pd.read_csv(C.REPORTS_DIR / "shap_importance.csv", index_col=0)
    return preds, metrics, shap


st.title("⚡ GridWise — day-ahead electricity demand forecasting for Great Britain")
live_tab, research_tab = st.tabs(["Live forecast", "Research backtest (2019–2020)"])

# ---------------------------------------------------------------- live tab
with live_tab:
    live = load_live()
    if live is None:
        st.info("No live forecast yet. Run `python scripts/daily_forecast.py`.")
    else:
        latest, hist, act, status = live
        acc = status.get("live_accuracy") or {}
        day = pd.Timestamp(status["target_date"]).strftime("%A %d %B %Y")
        st.caption(f"Forecast for **{day}** · issued {status['issued_at_utc'][:16].replace('T', ' ')} UTC · "
                   f"retrained daily on Elexon BMRS national demand since {C.LIVE_TRAIN_START} + Open-Meteo weather")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Tomorrow's peak", f"{status['peak_forecast_mw'] / 1e3:.1f} GW",
                  f"at {status['peak_hour_local'][-5:]}", delta_color="off")
        c2.metric("Tomorrow's energy", f"{latest['forecast_mw'].sum() / 1e6:.2f} TWh")
        if acc:
            c3.metric(f"Live MAPE ({acc['days_scored']} days)", f"{acc['live_MAPE_%']:.2f}%")
            c4.metric("Live 90% interval coverage", f"{acc['live_interval_coverage_%']:.1f}%", "target 90%",
                      delta_color="off")
        else:
            c3.metric("Model holdout MAPE (28 days)", f"{status['model']['holdout_MAPE_%']:.2f}%")

        fig = go.Figure()
        band_traces(fig, latest["t"], latest["lower_mw"], latest["upper_mw"])
        line(fig, latest["t"], latest["forecast_mw"], "Forecast", BLUE, "dash")
        fig.update_layout(title=f"Hourly forecast — {day}", height=380, **LAYOUT)
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Track record: forecasts vs what actually happened")
        past = hist[hist["target_date"] < status["target_date"]]
        if past.empty:
            st.write("Past forecasts will appear here once their day has passed.")
        else:
            window = act[act["t"] >= past["t"].min()]
            fig2 = go.Figure()
            band_traces(fig2, past["t"], past["lower_mw"], past["upper_mw"])
            line(fig2, past["t"], past["forecast_mw"], "Forecast (issued day before)", BLUE, "dash")
            line(fig2, window["t"], window["actual_mw"], "Actual", INK)
            fig2.update_layout(height=380, **LAYOUT)
            st.plotly_chart(fig2, use_container_width=True)
            if "backfill" in past and past["backfill"].astype(str).str.lower().eq("true").any():
                st.caption("Days marked as backfill were replayed using only load data available at 12:00 "
                           "the day before, but with observed rather than forecast weather.")
            if acc.get("daily_MAPE_%"):
                daily = pd.Series(acc["daily_MAPE_%"]).rename("MAPE %")
                st.bar_chart(daily, color=BLUE, y_label="Daily MAPE (%)", height=220)

        with st.expander("Download / API"):
            st.download_button("Download tomorrow's forecast (CSV)", latest.drop(columns="t").to_csv(index=False),
                               file_name=f"gridwise_{status['target_date']}.csv")
            st.json(status["model"])

# ---------------------------------------------------------------- research tab
with research_tab:
    if not (C.REPORTS_DIR / "metrics.json").exists():
        st.info("Run `python scripts/run_pipeline.py` to generate the research backtest.")
        st.stop()
    preds, metrics, shap = load_backtest()
    ex = metrics["excl_covid"]
    st.caption("Great Britain, NESO national demand (hourly) · expanding-window backtest Jan 2019 – Sep 2020 · retrained monthly")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("LightGBM MAPE", f"{ex['lightgbm']['MAPE_%']:.2f}%",
              f"{ex['lightgbm']['MAPE_%'] - ex['seasonal_naive']['MAPE_%']:.2f} pp vs naive", delta_color="inverse")
    c2.metric("Skill vs seasonal naive (MAE)", f"{metrics['skill_vs_naive_%']['lightgbm']:.0f}%")
    c3.metric("90% interval coverage", f"{ex['interval_90']['coverage_%']:.1f}%", "target 90%", delta_color="off")
    c4.metric("COVID-lockdown MAPE", f"{metrics['covid_lockdown']['lightgbm']['MAPE_%']:.2f}%")

    dates = sorted(set(preds.index.date))
    lo, hi = st.select_slider("Date range", options=dates, value=(dates[330], dates[336]))
    w = preds.loc[str(lo): str(hi)]
    show_base = st.multiselect("Compare with baselines", ["seasonal_naive", "ridge"], format_func=LABELS.get)
    fig = go.Figure()
    band_traces(fig, w.index, w["lower"], w["upper"])
    line(fig, w.index, w["actual"], "Actual", INK)
    line(fig, w.index, w["lightgbm"], "LightGBM", BLUE, "dash")
    for m, col in (("seasonal_naive", ORANGE), ("ridge", AQUA)):
        if m in show_base:
            line(fig, w.index, w[m], LABELS[m], col)
    fig.update_layout(height=420, **LAYOUT)
    st.plotly_chart(fig, use_container_width=True)

    left, right = st.columns(2)
    with left:
        st.subheader("Model comparison")
        seg = st.radio("Period", ["excl_covid", "covid_lockdown", "overall"], horizontal=True,
                       format_func=lambda s: {"excl_covid": "Normal", "covid_lockdown": "COVID lockdown",
                                              "overall": "All"}[s])
        st.dataframe(pd.DataFrame({LABELS[m]: metrics[seg][m] for m in LABELS}).T.round(2), use_container_width=True)
        st.write("**90% interval**", {k: round(v, 1) for k, v in metrics[seg]["interval_90"].items()})
    with right:
        st.subheader("Top forecast drivers (mean |SHAP|, GW)")
        top = (shap["mean_abs_shap_mw"] / 1e3).head(12).sort_values()
        bar = go.Figure(go.Bar(x=top.values, y=top.index, orientation="h", marker_color=BLUE,
                               hovertemplate="%{y}: %{x:.2f} GW<extra></extra>"))
        bar.update_layout(height=380, template="plotly_white", margin=dict(t=10, l=10, r=10, b=10))
        st.plotly_chart(bar, use_container_width=True)
