"""Project-wide settings: sample, file paths, model names and forecast design."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Data
START = "2000-01-01"
END = "2026-11-20"            # fixed end date keeps the sample identical across downloads
SERIES = ["DEXJPUS", "DGS2", "VIXCLS"]

RAW_DIR = ROOT / "data" / "raw"
SNAPSHOT = ROOT / "data" / "usdjpy_snapshot.csv"
DROPPED_DAYS = ROOT / "data" / "dropped_days.csv"
SOURCE_NOTE = ROOT / "data" / "SOURCE.txt"
OUTPUTS = ROOT / "outputs"
FORECASTS = OUTPUTS / "forecasts.csv"

# --- DELETE BEFORE SUBMISSION ------------------------------------------------
# Example forecast table used by app.py until outputs/forecasts.csv exists.
MOCK_FORECASTS = ROOT / "_delete_before_submission" / "mock_forecasts.csv"
# -----------------------------------------------------------------------------

# Sample split
EVAL_SHARE = 0.25             # last 25% of days form the evaluation window
HORIZONS = [1, 5]


def n_estimation(n_rows):
    """Number of rows in the estimation window (the first 75% of the sample)."""
    return int(n_rows * (1 - EVAL_SHARE))


# Models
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

# Forecast design
WINDOW_SCHEME = "rolling"     # "rolling" or "expanding"
WINDOW_LENGTH = 1000          # observations in a rolling window
REFIT_EVERY = 20              # re-estimate every 20 origins; parameters are held fixed in between
