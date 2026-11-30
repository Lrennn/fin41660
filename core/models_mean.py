"""
models_mean.py - mean models for the mean race.

Owner: Role A.  Task Guide: M1, M2, M3, M4.

Model names (config.MEAN_MODELS):
    "zero"       benchmark: forecast 0 (random walk in the exchange rate)
    "hist_mean"  benchmark: mean return in the training window (x h for a cumulative target)
    "ols"        r_{t+h} on dy2 and dvix from row t (direct forecast)
    "arima"      ARIMA(p, 0, q) with the order chosen by BIC on the estimation window (iterated forecast)

Target for horizon h, measured from origin t: r_{t+1} when h = 1;
for h = 5 follow the S5 decision on the Rules sheet (recommended: r_{t+1} + ... + r_{t+5}).

Role B's loop in forecast.py calls these two functions at every forecast origin.
"""

from core import config  # noqa: F401  (used once the functions are written)


def fit_mean(model, train, h):
    """Estimate `model` on `train` (all rows up to and including the origin) and return the fitted object.

    Rules:
      - OLS: use only rows whose h-step target is already known at the origin (drop the last h rows).
      - ARIMA: use the order fixed in task M2; never re-choose the order inside the loop.
    TODO (tasks M3, M4).
    """
    raise NotImplementedError(f"Role A, task M4, core/models_mean.py: fit_mean('{model}')")


def predict_mean(model, fitted, train, h):
    """Return ONE number: the forecast of the h-step target made at the last row of `train`.

    `fitted` is whatever fit_mean returned. On days without a refit, `train` has new rows but
    `fitted` is old: ARIMA can reuse its parameters with fitted.apply(train["r"].to_numpy()).
    TODO (tasks M3, M4).
    """
    raise NotImplementedError(f"Role A, task M4, core/models_mean.py: predict_mean('{model}')")
