"""
models_vol.py - variance models for the volatility race.

Owner: Role B.  Task Guide: M5, M6, M7.

Model names (config.VOL_MODELS):
    "roll_var"  benchmark: sample variance of the last 60 returns
    "ewma"      benchmark: RiskMetrics EWMA with lambda = 0.94
    "garch"     the specification chosen by BIC on the estimation window (task M5)

Forecasts are variances of r (r is in %, so variances are in %^2).
For h = 5 follow the S5 decision (recommended: the sum of the five daily variance forecasts).
"""

from core import config  # noqa: F401  (used once the functions are written)


def fit_vol(model, train, h):
    """Estimate `model` on `train` (all rows up to and including the origin) and return the fitted object.

    GARCH: arch_model(train["r"], mean="Constant", vol="GARCH", p=1, o=<0 or 1>, q=1, dist=<chosen>).fit(disp="off")
    TODO (tasks M5, M7).
    """
    raise NotImplementedError(f"Role B, task M7, core/models_vol.py: fit_vol('{model}')")


def predict_vol(model, fitted, train, h):
    """Return ONE number: the variance forecast for the h-step target made at the last row of `train`.

    GARCH on days without a refit: keep the old parameters and update with the new data,
    arch_model(train["r"], ...).fix(fitted.params).forecast(horizon=h, reindex=False).
    TODO (tasks M7, M8).
    """
    raise NotImplementedError(f"Role B, task M7, core/models_vol.py: predict_vol('{model}')")
