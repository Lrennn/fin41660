"""
forecast.py - the rolling forecast engine.

Owner: Role B.  Task Guide: M8, M9.

Output: ONE long table saved to outputs/forecasts.csv with exactly these six columns
    origin    date of the forecast origin t
    target    date of the last day of the target (t+1 for h = 1, t+5 for h = 5)
    h         forecast horizon (1 or 5)
    model     one of config.MEAN_MODELS + config.VOL_MODELS
    forecast  the model's forecast
    actual    the realised target (return for mean models, squared return for variance models)

Evaluation, plots, the app and reproduce.py read ONLY this table.
"""

import pandas as pd

from core import config, models_mean, models_vol

COLUMNS = ["origin", "target", "h", "model", "forecast", "actual"]


def fit_model(model, train, h):
    """Send the call to Role A's mean models or Role B's variance models."""
    if model in config.MEAN_MODELS:
        return models_mean.fit_mean(model, train, h)
    if model in config.VOL_MODELS:
        return models_vol.fit_vol(model, train, h)
    raise ValueError(f"Unknown model name: {model}")


def predict_model(model, fitted, train, h):
    """Send the call to Role A's mean models or Role B's variance models."""
    if model in config.MEAN_MODELS:
        return models_mean.predict_mean(model, fitted, train, h)
    if model in config.VOL_MODELS:
        return models_vol.predict_vol(model, fitted, train, h)
    raise ValueError(f"Unknown model name: {model}")


def realised(data, t, h, model):
    """Return the realised target for the forecast made at row index t.

    Mean models: r at t+1 (h = 1) or the h-day target from the S5 decision.
    Variance models: r^2 at t+1 (h = 1) or the h-day sum of squared returns.
    TODO (tasks M8, M9).
    """
    raise NotImplementedError("Role B, task M8, core/forecast.py: realised()")


def run_forecasts(data, scheme=config.WINDOW_SCHEME, window=config.WINDOW_LENGTH,
                  refit_every=config.REFIT_EVERY, horizons=tuple(config.HORIZONS), save_to=config.FORECASTS):
    """Loop over every forecast origin in the evaluation window and return the six-column table.

    The first origin is row config.n_estimation(len(data)) - 1, so the first target is the
    first evaluation day. See the Task Guide, task M8, for the loop.
    Saves the table to `save_to` (unless save_to is None) and returns it.
    TODO (task M8).
    """
    raise NotImplementedError("Role B, task M8, core/forecast.py: run_forecasts()")


def load_forecasts(path):
    """Read a forecast table and check it has the agreed six columns."""
    df = pd.read_csv(path, parse_dates=["origin", "target"])
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    return df[COLUMNS]
