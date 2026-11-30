"""
config.py - shared settings for the whole project.

Owner: Role A (task D5). Forecast-design values: Role B (task M8).
Everyone imports from here. Never type these values into other files.
Record every change on the Rules sheet of the Excel to-do list.
"""

from pathlib import Path

# Project folder (the folder that contains app.py). Paths below work from any working directory.
ROOT = Path(__file__).resolve().parent.parent

# ------------------------------------------------------------------ data (task D5)
START = "2000-01-01"
END = "2026-11-27"            # fixed end date, so new data never changes our numbers
SERIES = ["DEXJPUS", "DGS2", "VIXCLS"]

SNAPSHOT = ROOT / "data" / "usdjpy_snapshot.csv"
DROPPED_DAYS = ROOT / "data" / "dropped_days.csv"
FORECASTS = ROOT / "outputs" / "forecasts.csv"
MOCK_FORECASTS = ROOT / "tests" / "mock_forecasts.csv"
OUTPUTS = ROOT / "outputs"

# ------------------------------------------------------------------ sample split
EVAL_SHARE = 0.25             # last 25% of days = evaluation window
HORIZONS = [1, 5]


def n_estimation(n_rows):
    """Number of rows in the estimation window (the first 75% of the sample)."""
    return int(n_rows * (1 - EVAL_SHARE))


# ------------------------------------------------------------------ models
MEAN_MODELS = ["zero", "hist_mean", "ols", "arima"]
VOL_MODELS = ["roll_var", "ewma", "garch"]
BENCHMARK = {"mean": "zero", "vol": "roll_var"}

MODEL_LABELS = {
    "zero": "Random walk (zero)",
    "hist_mean": "Historical mean",
    "ols": "OLS",
    "arima": "ARIMA",
    "roll_var": "Rolling variance (60d)",
    "ewma": "EWMA (0.94)",
    "garch": "GARCH",
}

# ------------------------------------------------------------------ forecast design (task M8, Role B)
# Defaults - Role B confirms or changes them BEFORE looking at any evaluation results.
WINDOW_SCHEME = "rolling"     # "rolling" or "expanding"
WINDOW_LENGTH = 1000          # days in a rolling window
REFIT_EVERY = 20              # re-estimate every 20 origins; update with fixed parameters in between
