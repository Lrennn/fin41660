"""
evaluation.py - losses, loss ratios, the Diebold-Mariano test and the scoreboard.

Owner: Role C.  Task Guide: E2, E3, E4, E5, E6, E7.
The brief's FAQ requires this code to be written by the group (or to show we understand any library we call).

Benchmarks: config.BENCHMARK = {"mean": "zero", "vol": "roll_var"}.
Loss used in the DM test: squared error (mean race), QLIKE (volatility race).
Sign convention: d_t = loss(model) - loss(benchmark); a negative DM statistic means the model is better.
"""

from core import config  # noqa: F401  (used once the functions are written)


# ------------------------------------------------------------------ daily losses (one value per day)
def squared_errors(actual, forecast):
    """Return the array of daily squared errors (actual - forecast)^2.  TODO (task E2)."""
    raise NotImplementedError("Role C, task E2, core/evaluation.py: squared_errors()")


def qlike_losses(actual_var, forecast_var):
    """Return the array of daily QLIKE losses ln(f) + a / f. Raise ValueError if any f <= 0.  TODO (task E3)."""
    raise NotImplementedError("Role C, task E3, core/evaluation.py: qlike_losses()")


# ------------------------------------------------------------------ summary losses (one number)
def rmse(actual, forecast):
    """Root mean squared error.  TODO (task E2). Check: actual [1,2,3], forecast [1,1,1] -> 1.2910."""
    raise NotImplementedError("Role C, task E2, core/evaluation.py: rmse()")


def mae(actual, forecast):
    """Mean absolute error.  TODO (task E2). Check: actual [1,2,3], forecast [1,1,1] -> 1.0000."""
    raise NotImplementedError("Role C, task E2, core/evaluation.py: mae()")


def qlike(actual_var, forecast_var):
    """Mean QLIKE loss.  TODO (task E3)."""
    raise NotImplementedError("Role C, task E3, core/evaluation.py: qlike()")


# ------------------------------------------------------------------ comparison
def dm_test(loss_model, loss_bench, h):
    """Diebold-Mariano test with HAC variance (h - 1 lags) and the HLN correction.

    Inputs are daily losses over the SAME days. Returns a dict with keys:
    "dbar", "dm", "dm_hln", "p_value".  TODO (task E5); cross-check in task E6.
    """
    raise NotImplementedError("Role C, task E5, core/evaluation.py: dm_test()")


def scoreboard(forecasts, h, race):
    """Return the scoreboard table for one race ("mean" or "vol") and one horizon h.

    `forecasts` is the six-column table (already cut to the evaluation window the user chose).
    One row per model, benchmark first. Columns:
      mean race: model, RMSE, MAE, RMSE ratio, MAE ratio, DM stat, p-value
      vol race:  model, Var RMSE, QLIKE, Var RMSE ratio, QLIKE ratio, DM stat, p-value
    Mean race: add a last row "OLS vs ARIMA" with only the DM columns filled.
    Match model and benchmark rows on (target, h) before computing anything.

    The app AND reproduce.py both call this function - that is how their numbers match.
    TODO (task E7).
    """
    raise NotImplementedError(f"Role C, task E7, core/evaluation.py: scoreboard(race='{race}')")
