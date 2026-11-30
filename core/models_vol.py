# --- DELETE BEFORE SUBMISSION ------------------------------------------------
# Variance models for the volatility race: roll_var, ewma, garch (config.VOL_MODELS).
# core/forecast.py will call two functions defined here:
#   fit_vol(model, train, h)            -> fitted object
#   predict_vol(model, fitted, train, h) -> one float: variance forecast of the h-day target
# Forecasts are variances of r (squared percent).
# Choose the GARCH specification by BIC on the estimation window only, then keep it fixed.
# -----------------------------------------------------------------------------
