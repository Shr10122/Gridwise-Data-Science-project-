# ⚡ GridWise — Probabilistic Day-Ahead Electricity Demand Forecasting for Great Britain

GridWise forecasts **hourly national electricity demand for Great Britain one day ahead**, with
**calibrated 90 % prediction intervals**, using official NESO / Elexon demand data and weather
from 10 cities. It's evaluated the way a utility would evaluate it: in a strict walk-forward
backtest that includes the COVID-19 lockdown as a stress test.

![Forecast vs actual](reports/figures/forecast_week.png)

## 🔴 Live daily service

GridWise runs as a **production forecasting service**. Every day a GitHub Actions job pulls fresh
GB national demand (Elexon BMRS) and weather forecasts (Open-Meteo), retrains the models,
publishes tomorrow's 24-hour forecast, and scores its past forecasts against actual demand.

- **Dashboard:** *add your Streamlit URL here*
- **API:** `GET /forecast/latest`, `/forecast/{date}`, `/accuracy` (FastAPI, see [DEPLOY.md](DEPLOY.md))
- **Track record:** [`forecasts/status.json`](forecasts/status.json) holds live MAPE and interval coverage, updated daily.
  First 14 days (20 Nov – 3 Dec 2026): **MAPE 2.65 %**, **90 % interval coverage 92.7 %**.

## Results (walk-forward backtest, Jan 2019 – Sep 2020, retrained monthly)

| Model | MAPE | MAE | vs. seasonal naive |
|---|---|---|---|
| Seasonal naive (demand one week ago) | 6.68 % | 1,888 MW | — |
| Ridge regression (same features) | 4.06 % | 1,096 MW | −42 % error |
| **LightGBM** | **3.06 %** | **855 MW** | **−55 % error** |

*(Periods outside the COVID lockdown; full breakdown in [`reports/metrics.json`](reports/metrics.json).)*

- **Calibrated uncertainty:** Conformalized Quantile Regression gives 90 % intervals with **91.3 % empirical coverage** (mean width ≈ 4.2 GW).
- **Stress test:** during the first UK lockdown (23 Mar – 31 May 2020), MAPE rose to **6.6 %** and interval coverage fell to 83 %. The model over-forecast demand by about 5 % on average (up to 15 % in the first weeks) while offices and industry shut, which shows up clearly in the bias plot.
- **Weather matters, and so does wind:** temperature and wind both rank among the top drivers. GB national demand is measured at the transmission grid, so wind and solar farms embedded in the distribution network *reduce* it, and cold, windy days behave differently from cold, still ones. Adding realistic weather-forecast noise (σ = 1.5 °C) changes MAPE by only +0.02 pp.

| Error by hour | COVID-19 stress test | Explainability (SHAP) |
|---|---|---|
| ![](reports/figures/error_by_hour.png) | ![](reports/figures/covid_bias.png) | ![](reports/figures/shap_importance.png) |

## What makes it rigorous

1. **No look-ahead leakage.** Forecasts for day D are issued at 12:00 on D-1, so every demand feature is lagged ≥ 48 h. A unit test (`tests/test_features.py`) tampers with the most recent 48 h of data and asserts the features don't change.
2. **Walk-forward evaluation.** An expanding-window backtest with 21 monthly retrains and a 48 h embargo between training and test data. No random splits.
3. **Strong baselines.** Results are reported as skill over the seasonal-naive benchmark that utilities actually use, plus a linear model trained on the same features.
4. **Domain features.** Population-weighted weather; heating and cooling degree-hours; thermal-inertia rolling temperatures; UK bank holidays, bridge days and the Christmas period. A **population-weighted holiday share** handles the separate Scottish and England & Wales bank-holiday calendars (e.g. 2 January, Easter Monday, the August bank holiday).
5. **Data quality.** The first version of the backtest used the ENTSO-E GB load series from Open Power System Data. It turned out to contain under-reported hours (e.g. 874 MW at 20:00 on 13 June 2019, when real demand was about 30 GW), which pushed the error above 20 % for whole months. Switching to NESO's official settlement data cut the backtest MAPE from 6.4 % to 3.1 %. The pipeline also removes outliers (median ± 6·MAD per hour-of-week), interpolates short gaps, keeps only hours where both half-hourly readings exist, and maps settlement periods to UTC correctly on the 46- and 50-period clock-change days.
6. **Uncertainty quantification.** Quantile LightGBM with a conformal correction, fit on a held-out 8-week calibration window in every fold, scored with coverage, interval width and the Winkler score.

## Project structure

```
GridWise/
├── src/gridwise/
│   ├── config.py      # paths, data sources, backtest settings
│   ├── data.py        # download + clean NESO demand and Open-Meteo weather
│   ├── features.py    # leakage-safe calendar / weather / lag features
│   ├── models.py      # baselines, LightGBM, conformalized quantile regression
│   └── evaluate.py    # walk-forward backtest + metrics
│   └── live.py        # live daily job: fetch → retrain → forecast → score
├── scripts/
│   ├── run_pipeline.py       # research backtest → figures + metrics
│   └── daily_forecast.py     # daily forecasting job (with --backfill)
├── service/api.py            # FastAPI forecast service
├── app/dashboard.py          # Streamlit dashboard (live + research tabs)
├── forecasts/                # published daily forecasts, actuals, live accuracy
├── tests/                    # leakage, conformal coverage, API and DST tests
├── .github/workflows/        # daily forecast cron + CI tests
├── Dockerfile, docker-compose.yml, render.yaml
└── reports/                  # backtest metrics, predictions, SHAP, figures
```

## Quick start

```bash
pip install -r requirements.txt
pytest -q                           # tests
python scripts/run_pipeline.py      # research backtest (~6 min, data downloaded once)
python scripts/daily_forecast.py    # live forecast for tomorrow
streamlit run app/dashboard.py      # dashboard
uvicorn service.api:app             # API at http://localhost:8000/docs
```

Deployment (GitHub Actions + Streamlit Cloud + Render, all on free tiers): see **[DEPLOY.md](DEPLOY.md)**.

## Data

- **Demand (research):** [NESO Historic Demand Data](https://www.neso.energy/data-portal/historic-demand-data), half-hourly GB National Demand (ND), 2015-01 – 2020-09, averaged to hourly.
- **Demand (live):** [Elexon BMRS Insights API](https://bmrs.elexon.co.uk/api-documentation), initial national demand outturn (INDO), half-hourly and near real time, from 2023 onward. No API key needed.
- **Weather:** [Open-Meteo](https://open-meteo.com/), hourly temperature, humidity, cloud cover, wind and solar radiation for 10 GB cities (London, Birmingham, Manchester, Leeds, Glasgow, Newcastle, Liverpool, Bristol, Edinburgh, Cardiff), weighted by population. The live service uses the Open-Meteo forecast API for upcoming days.

Scope is **Great Britain** (England, Scotland, Wales). Northern Ireland is part of the separate all-island Irish grid.

## Limitations and next steps

- The backtest uses observed weather, while a live system would use a weather forecast. The noise experiment suggests the effect is small, though GB demand is more weather-sensitive in winter cold snaps.
- Add a structural-break or regime feature (e.g. mobility data) to adapt faster to shocks like COVID.
- Add drift alerts, e.g. open a GitHub issue automatically when live MAPE over 7 days exceeds 4 %.
- Model embedded solar and wind explicitly (NESO publishes both), instead of letting weather features stand in for them.
- Add Northern Ireland via the all-island Irish grid (EirGrid), or a regional model by GSP group.
