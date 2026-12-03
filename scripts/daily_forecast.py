"""Run the GridWise daily forecasting job.

Usage:
    python scripts/daily_forecast.py                 # forecast tomorrow (Europe/London)
    python scripts/daily_forecast.py --date 2026-12-05
"""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gridwise.live import next_local_day, run_daily  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", type=date.fromisoformat, help="target local date (default: tomorrow)")
    ap.add_argument("--backfill", type=int, default=0, metavar="N",
                    help="first replay the previous N days as of 12:00 the day before each")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.backfill:
        today = next_local_day() - timedelta(days=1)
        for k in range(args.backfill, 0, -1):
            run_daily(today - timedelta(days=k - 1))
    out = run_daily(args.date)
    print(out[["timestamp_local", "forecast_mw", "lower_mw", "upper_mw"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
