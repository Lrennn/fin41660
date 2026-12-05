"""Rolling out-of-sample forecasts for every model and horizon.

Output: one long table with the columns
    origin    forecast origin t
    target    last day of the forecast target
    h         forecast horizon in days
    model     model name (config.MEAN_MODELS + config.VOL_MODELS)
    forecast  forecast made at the origin
    actual    realised value of the target (return for mean models, squared return for variance models)
"""

import time
import warnings

import numpy as np
import pandas as pd

from core import config
from core import models_mean as mm
from core import models_vol as mv

COLUMNS = ["origin", "target", "h", "model", "forecast", "actual"]

# --- DELETE BEFORE SUBMISSION ------------------------------------------------
# Write run_forecasts below: loop over every origin of the evaluation window
# (first origin = last row of the estimation window), call fit_mean / predict_mean
# and fit_vol / predict_vol, record the realised target, and save the six-column
# table to config.FORECASTS. reproduce.py calls run_forecasts(data).
# Window scheme, length and refit frequency: config.WINDOW_SCHEME / WINDOW_LENGTH / REFIT_EVERY.
# -----------------------------------------------------------------------------

# ===========================================================================
# REPORT 4.2 · HORIZONS: h = 1 (required) and h = 5 (extra credit)
# ===========================================================================
HORIZONS = tuple(getattr(config, "HORIZONS", (1, 5)))

# ===========================================================================
# REPORT 4.1 / 4.2 · DESIGN SUMMARY
# ===========================================================================
# Design (core/config.py):
#   * the first origin is the last row of the estimation window, so the first
#     target is the first day of the evaluation window;
#   * train = data up to and including the origin: the last WINDOW_LENGTH rows
#     if WINDOW_SCHEME is "rolling", all rows so far if it is "recursive";
#   * models are re-estimated every REFIT_EVERY origins; in between the last
#     estimates are kept and only the data window moves forward;
#   * targets are cumulative over h days, as in core/models_mean.py:
#       mean models      r_{t+1} + ... + r_{t+h}
#       variance models  r_{t+1}^2 + ... + r_{t+h}^2


# ===========================================================================
# REPORT 4.2 · TARGETS: cumulative h-day return (mean race) and squared return (variance proxy)
# ===========================================================================
def h_day_targets(r, h):
    """Realised cumulative h-day targets aligned with origin t (last h values are NaN)."""
    r = pd.Series(r, dtype=float)
    ahead = lambda s: s[::-1].rolling(h).sum()[::-1].shift(-1)   # sum of the next h values
    return ahead(r), ahead(r ** 2)


# ===========================================================================
# REPORT 4.1 / 4.2 · INPUT CHECKS (the app must not crash on invalid inputs)
# ===========================================================================
def check_design(n_obs, n_eval, window, horizons, refit_every, scheme):
    """Raise ValueError with a plain message when the design cannot run (the app shows it)."""
    if scheme not in ("rolling", "recursive", "expanding"):
        raise ValueError(f"Window scheme must be 'rolling' or 'recursive', not '{scheme}'.")
    if not horizons or any(int(h) != h or h < 1 for h in horizons):
        raise ValueError("Horizons must be positive whole numbers, e.g. (1, 5).")
    if int(refit_every) != refit_every or refit_every < 1:
        raise ValueError("The refit frequency must be a whole number of days, at least 1.")
    if n_eval <= max(horizons):
        raise ValueError(f"The evaluation window ({n_eval} days) must be longer than the "
                         f"longest horizon ({max(horizons)} days).")
    if n_obs - n_eval < window:
        raise ValueError(f"The evaluation window is too long: it leaves {n_obs - n_eval} days "
                         f"for estimation, fewer than the {window}-day window. "
                         f"Use at most {n_obs - window} evaluation days.")


# ===========================================================================
# REPORT 4.1 / 4.2 · THE FORECAST LOOP (reproduce.py calls run_forecasts(data))
# ===========================================================================
def run_forecasts(data, n_eval=None, horizons=None, progress=None, save=True):
    """Produce forecasts at every origin of the evaluation window and return the forecast table.

    reproduce.py calls run_forecasts(data): every setting then comes from core/config.py
    and the table is saved to config.FORECASTS. The app may pass a different evaluation
    length (n_eval, in days) or horizons, a progress callback (called with a number
    between 0 and 1) and save=False so that the saved results are not overwritten.
    """
    T = len(data)
    n_eval = int(n_eval if n_eval is not None else T - config.n_estimation(T))
    horizons = tuple(int(h) for h in (horizons or HORIZONS))
    window, refit_every = int(config.WINDOW_LENGTH), int(config.REFIT_EVERY)
    scheme = config.WINDOW_SCHEME
    check_design(T, n_eval, window, horizons, refit_every, scheme)

    # [4.2] realised targets for every horizon
    targets = {h: h_day_targets(data["r"], h) for h in horizons}
    # [4.1] split: first origin = last day of the estimation window,
    #       so the first target is the first day of the evaluation window
    n_est = T - n_eval
    origins = range(n_est - 1, T - 1 - min(horizons) + 1)

    fitted, failures, rows = {}, [], []
    start = time.time()
    for i, t in enumerate(origins):
        # [4.2] rolling window: the last WINDOW_LENGTH days up to and including t
        lo = t - window + 1 if scheme == "rolling" else 0
        train = data.iloc[lo:t + 1]                      # never contains anything after t
        # [4.2] re-estimate every REFIT_EVERY origins; otherwise update with the newest data
        refit = (i % refit_every == 0)
        origin = data.index[t]

        for h in horizons:
            if t + h > T - 1:                            # target not observed yet
                continue
            mean_target, var_target = targets[h]
            target = data.index[t + h]

            # Mean race (A's models): OLS, ARIMA and the zero / historical-mean benchmarks [4.3]
            for m in config.MEAN_MODELS:
                key = (m, h)                             # OLS depends on h: one fit per horizon
                if refit or key not in fitted:
                    _fit(fitted, key, lambda: mm.fit_mean(m, train, h), failures, origin)
                fc = _forecast(lambda: mm.predict_mean(m, fitted.get(key), train, h),
                               failures, origin, m, h)
                rows.append((origin, target, h, m, fc, mean_target.iloc[t]))

            # Volatility race (B): GARCH [3.3] against rolling variance and EWMA [4.3]
            for m in config.VOL_MODELS:
                key = (m, None)                          # variance estimates do not depend on h
                if h == horizons[0] and (refit or key not in fitted):
                    _fit(fitted, key, lambda: mv.fit_vol(m, train, h), failures, origin)
                fc = _forecast(lambda: mv.predict_vol(m, fitted.get(key), train, h),
                               failures, origin, m, h)
                rows.append((origin, target, h, m, fc, var_target.iloc[t]))

        if progress is not None:
            progress((i + 1) / len(origins))

    table = pd.DataFrame(rows, columns=COLUMNS)
    table.attrs.update(n_eval=n_eval, horizons=horizons, window=window, scheme=scheme,
                       refit_every=refit_every, seconds=round(time.time() - start, 1),
                       failures=failures)
    if failures:
        warnings.warn(f"{len(failures)} fits or forecasts failed; see table.attrs['failures'].")
    # Output: the six-column table for evaluation (C, sections 4.4-4.5, 5.2-5.3) and the app (D)
    if save:
        config.FORECASTS.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(config.FORECASTS, index=False)
    return table


def _fit(fitted, key, fn, failures, origin):
    """Re-estimate one model; on failure keep the previous estimates and record it."""
    try:
        fitted[key] = fn()
        if getattr(fitted[key], "convergence_flag", 0) != 0:      # GARCH optimiser warning
            failures.append((origin, key[0], key[1], "optimiser did not converge"))
    except Exception as err:
        failures.append((origin, key[0], key[1], f"fit failed: {err}"))


def _forecast(fn, failures, origin, model, h):
    """Run one forecast; record a failure and return NaN instead of crashing."""
    try:
        value = float(fn())
        return value if np.isfinite(value) else np.nan
    except Exception as err:
        failures.append((origin, model, h, f"forecast failed: {err}"))
        return np.nan


def load_forecasts(path=config.FORECASTS):
    """Read a forecast table and check that it has the expected columns."""
    df = pd.read_csv(path, parse_dates=["origin", "target"])
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    return df[COLUMNS]


if __name__ == "__main__":
    from core.data import load_data

    table = run_forecasts(load_data())
    a = table.attrs
    print(f"Saved {len(table):,} forecasts to {config.FORECASTS} in {a['seconds']} s")
    print(f"Design: {a['scheme']} window of {a['window']} days, refit every {a['refit_every']}, "
          f"{a['n_eval']} evaluation days, horizons {a['horizons']}")
    print(f"Failures: {len(a['failures'])}")
    print("\nAverage forecast vs average realised target (a quick sanity check):")
    print(table.groupby(["h", "model"])[["forecast", "actual"]].mean().round(4))