"""Rolling out-of-sample forecasts for every model and horizon.

Output: one long table with the columns
    origin    forecast origin t
    target    last day of the forecast target
    h         forecast horizon in days
    model     model name (config.MEAN_MODELS + config.VOL_MODELS)
    forecast  forecast made at the origin
    actual    realised value of the target (return for mean models, squared return for variance models)
"""

import pandas as pd

from core import config

COLUMNS = ["origin", "target", "h", "model", "forecast", "actual"]

# --- DELETE BEFORE SUBMISSION ------------------------------------------------
# Write run_forecasts below: loop over every origin of the evaluation window
# (first origin = last row of the estimation window), call fit_mean / predict_mean
# and fit_vol / predict_vol, record the realised target, and save the six-column
# table to config.FORECASTS. reproduce.py calls run_forecasts(data).
# Window scheme, length and refit frequency: config.WINDOW_SCHEME / WINDOW_LENGTH / REFIT_EVERY.
# -----------------------------------------------------------------------------


def run_forecasts(data):
    """Produce forecasts at every origin of the evaluation window and return the forecast table."""
    raise NotImplementedError


def load_forecasts(path=config.FORECASTS):
    """Read a forecast table and check that it has the expected columns."""
    df = pd.read_csv(path, parse_dates=["origin", "target"])
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    return df[COLUMNS]
