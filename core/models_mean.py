# --- DELETE BEFORE SUBMISSION ------------------------------------------------
# Mean models for the mean race: zero, hist_mean, ols, arima (config.MEAN_MODELS).
# core/forecast.py will call two functions defined here:
#   fit_mean(model, train, h)            -> fitted object
#   predict_mean(model, fitted, train, h) -> one float: forecast of the h-day target
# `train` = prepared data up to and including the forecast origin.
# Choose the ARIMA order on the estimation window only, then keep it fixed.
# -----------------------------------------------------------------------------
