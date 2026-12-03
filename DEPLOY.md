# Running & deploying GridWise

The live service runs entirely on **free tiers** and needs no API keys or server:

```
 GitHub Actions (daily 10:15 UTC)                 Streamlit Community Cloud
 ┌───────────────────────────────┐   git push    ┌──────────────────────────┐
 │ fetch demand (Elexon BMRS)    │ ────────────▶ │ dashboard reads          │
 │ fetch weather (Open-Meteo)    │  forecasts/   │ forecasts/*.csv          │
 │ retrain LightGBM + CQR        │               └──────────────────────────┘
 │ forecast tomorrow, score past │               ┌──────────────────────────┐
 │ commit forecasts/ to the repo │ ────────────▶ │ Render (optional): API   │
 └───────────────────────────────┘  auto-deploy  │ /forecast/latest, ...    │
                                                 └──────────────────────────┘
```

## 1. Run everything locally (Windows / PowerShell)

```powershell
cd C:\Users\Shreyas\GridWise
pip install -r requirements.txt

pytest -q                                   # 9 tests: leakage, conformal coverage, API, DST
python scripts/run_pipeline.py              # research backtest 2019-2020 (~6 min)
python scripts/daily_forecast.py            # live GB forecast for tomorrow (~2 min)
python scripts/daily_forecast.py --backfill 14   # replay the last 14 days for a track record

streamlit run app/dashboard.py              # dashboard  -> http://localhost:8501
uvicorn service.api:app --reload            # API        -> http://localhost:8000/docs
```

Output of the daily job (all committed to git, so the cloud dashboard can read them):

| File | Contents |
|---|---|
| `forecasts/latest.csv` | tomorrow's 24 hourly forecasts with 90 % interval |
| `forecasts/daily/YYYY-MM-DD.csv` | archive, one file per target day |
| `forecasts/history.csv` | every forecast ever issued (used for scoring) |
| `forecasts/actuals.csv` | observed load, last 60 days |
| `forecasts/status.json` | issue time, model holdout accuracy, live accuracy, peak |

**Optional – run it every day on your own PC:** `.\scripts\schedule_windows.ps1` registers a
Task Scheduler job (11:30 daily). Remove it again with
`Unregister-ScheduledTask -TaskName "GridWise Daily Forecast" -Confirm:$false`.

## 2. Put it on GitHub

1. Create an **empty public repository** at <https://github.com/new> called `GridWise`
   (no README, no .gitignore — the project already has them).
2. Push:
   ```powershell
   cd C:\Users\Shreyas\GridWise
   git remote add origin https://github.com/<your-username>/GridWise.git
   git push -u origin main
   ```
3. In the repo: **Settings → Actions → General → Workflow permissions → "Read and write permissions"** → Save.
   (The daily job needs this to commit forecasts.)
4. **Actions tab → "Daily forecast" → Run workflow** once to check it works. From then on it
   runs automatically every day at 10:15 UTC.

> GitHub pauses scheduled workflows in repositories with no activity for 60 days. The daily
> forecast commit is activity, but if you ever see the workflow disabled, re-enable it in the Actions tab.

## 3. Deploy the dashboard (Streamlit Community Cloud, free)

1. Go to <https://share.streamlit.io> and sign in with GitHub.
2. **Create app → Deploy a public app from GitHub**
   - Repository: `<your-username>/GridWise`, Branch: `main`
   - Main file path: `app/dashboard.py`
   - App URL: pick something like `gridwise-forecast`
   - Advanced settings → Python version **3.12**
3. Deploy. Every daily forecast commit triggers an automatic refresh.

Put the resulting URL (e.g. `https://gridwise-forecast.streamlit.app`) at the top of the README and on your CV.

## 4. Deploy the API (optional, Render free tier)

1. <https://render.com> → **New + → Blueprint** → select the GridWise repo (it reads `render.yaml`).
2. After the build: `https://gridwise-api.onrender.com/docs`.
   Free instances sleep when idle, so the first request takes ~30 s.

Or run the full stack locally with Docker:

```powershell
docker compose up --build      # API :8000, dashboard :8501, forecaster job every 24 h
```

## API reference

| Endpoint | Returns |
|---|---|
| `GET /health` | `ok` / `stale` (no forecast for > 30 h) and forecast age |
| `GET /forecast/latest` | tomorrow's 24 h forecast, interval, peak |
| `GET /forecast/{date}` | a past or current forecast, e.g. `/forecast/2026-12-04` |
| `GET /forecasts?limit=30` | available forecast dates |
| `GET /accuracy` | live MAPE, interval coverage and daily errors, plus model holdout metrics |

> The first run downloads GB demand since 2023 from Elexon in 28-day pieces (~55 requests) and
> caches it in `data/live/`; later runs only fetch the last few days.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Weather forecast does not cover the target day` | Open-Meteo was briefly unavailable; re-run the job. |
| Log says `Load data is stale` | Elexon publishes with a delay; the forecast still runs using the most recent data. |
| Workflow fails at the "Commit forecast" step | Workflow permissions are not set to read/write (step 2.3). |
| VS Code says packages are "not installed" | Ctrl+Shift+P → *Python: Select Interpreter* → choose Python 3.13 (`...\Python313\python.exe`). |
