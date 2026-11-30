# --- DELETE BEFORE SUBMISSION ------------------------------------------------
# Forecast evaluation, written by us (brief FAQ): RMSE, MAE, QLIKE, loss ratios,
# and the Diebold-Mariano test (HAC variance with h - 1 lags, HLN correction).
# Benchmarks: config.BENCHMARK. DM loss: squared error (mean race), QLIKE (vol race).
# app.py and reproduce.py call scoreboard(forecasts, h, race), race = "mean" or "vol":
#   one row per model, benchmark first;
#   mean race: model, RMSE, MAE, RMSE ratio, MAE ratio, DM stat, p-value (+ OLS vs ARIMA row)
#   vol race:  model, Var RMSE, QLIKE, Var RMSE ratio, QLIKE ratio, DM stat, p-value
# -----------------------------------------------------------------------------


def scoreboard(forecasts, h, race):
    """Scoreboard of one race ("mean" or "vol") at horizon h."""
    raise NotImplementedError
