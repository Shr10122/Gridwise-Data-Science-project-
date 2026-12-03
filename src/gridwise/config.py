"""Central configuration for GridWise."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# NESO (Great Britain's electricity system operator) Historic Demand Data: half-hourly
# National Demand (ND), one CSV per year, public, no API key. Files are found by name in
# NESO's CKAN catalogue because their download URLs are opaque resource ids.
# GB = England, Scotland, Wales (one grid); Northern Ireland belongs to the all-island Irish grid.
NESO_PACKAGE_URL = "https://api.neso.energy/api/3/action/package_show"
NESO_DATASET = "historic-demand-data"

START_DATE = "2015-01-01"
END_DATE = "2020-09-30"
LOCAL_TZ = "Europe/London"

# Population-weighted weather: largest GB metro areas (built-up area population, millions)
CITIES = {
    "london": (51.51, -0.13, 9.8),
    "birmingham": (52.49, -1.89, 2.6),
    "manchester": (53.48, -2.24, 2.8),
    "leeds": (53.80, -1.55, 1.8),
    "glasgow": (55.86, -4.25, 1.0),
    "newcastle": (54.98, -1.61, 0.8),
    "liverpool": (53.41, -2.98, 0.9),
    "bristol": (51.45, -2.59, 0.7),
    "edinburgh": (55.95, -3.19, 0.5),
    "cardiff": (51.48, -3.18, 0.5),
}
WEATHER_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "cloud_cover",
    "wind_speed_10m",
    "shortwave_radiation",
]

# Day-ahead setting: forecasts for day D are issued at 12:00 on D-1, so the most
# recent load observation is at least 36 h old. We use 48 h as a safe minimum lag.
MIN_LAG_HOURS = 48

# Backtest: expanding-window, retrained monthly
BACKTEST_START = "2019-01-01"
CALIBRATION_WEEKS = 8  # held out before each fold for conformal calibration
QUANTILES = (0.05, 0.5, 0.95)  # 90 % prediction interval
COVID_LOCKDOWN = ("2020-03-23", "2020-05-31")  # first UK lockdown, until phased reopening

RANDOM_STATE = 42

# ---- Live daily service --------------------------------------------------------
LIVE_DIR = DATA_DIR / "live"
FORECAST_DIR = ROOT / "forecasts"
MODEL_DIR = ROOT / "models"
# Elexon BMRS Insights API: half-hourly GB national demand outturn (INDO), no API key, <= 28 days per call
ELEXON_DEMAND_URL = "https://data.elexon.co.uk/bmrs/api/v1/demand/outturn"
ELEXON_MAX_DAYS = 28
LIVE_TRAIN_START = "2023-01-01"  # after the 2022 energy-crisis demand shock
LIVE_HOLDOUT_DAYS = 28  # recent window used to report model accuracy at train time
