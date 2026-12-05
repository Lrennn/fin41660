"""Forecast evaluation, written by us (brief, section 7): losses, loss ratios and tests.

Every function works only on the rows of the forecast table it receives
(columns origin, target, h, model, forecast, actual), never on a file,
so the app's results update when the evaluation-window slider moves.

Conventions (report sections 4.4 and 4.5)
-----------------------------------------
* Loss differential: d_t = L(model)_t - L(benchmark)_t.
  A NEGATIVE DM statistic means the model is MORE accurate than the benchmark.
* DM loss: squared error in the mean race, QLIKE in the volatility race.
* Long-run variance of d_t: autocovariances up to lag h - 1 (h-step errors overlap),
  equal weights as in Diebold and Mariano (1995); Bartlett weights are used instead
  if that estimate is not positive. The statistic is multiplied by the
  Harvey-Leybourne-Newbold (1997) correction and compared with a t(T-1) distribution.
* QLIKE = ln(f) + a / f can be negative, so a ratio QLIKE_model / QLIKE_bench has no
  meaning. The volatility scoreboard reports the QLIKE DIFFERENCE (model minus benchmark;
  negative = model better) and uses the variance-RMSE ratio as its loss ratio.
* Mean race also reports the Clark-West (2007) test, because every mean model nests
  the zero-forecast benchmark and the DM test is undersized for nested models.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from core import config

ALPHA = 0.05


# ---------------------------------------------------------------------------
# Loss functions (per observation)
# ---------------------------------------------------------------------------
def squared_error(forecast, actual):
    return (np.asarray(actual) - np.asarray(forecast)) ** 2


def absolute_error(forecast, actual):
    return np.abs(np.asarray(actual) - np.asarray(forecast))


def qlike(forecast, actual):
    """QLIKE loss ln(f) + a / f for a variance forecast f > 0 and a variance proxy a."""
    f = np.asarray(forecast, dtype=float)
    if np.any(f <= 0):
        raise ValueError("QLIKE needs strictly positive variance forecasts.")
    return np.log(f) + np.asarray(actual) / f


def rmse(forecast, actual):
    return float(np.sqrt(np.mean(squared_error(forecast, actual))))


def mae(forecast, actual):
    return float(np.mean(absolute_error(forecast, actual)))


# ---------------------------------------------------------------------------
# HAC long-run variance and the Diebold-Mariano test
# ---------------------------------------------------------------------------
def _autocov(x, k):
    """Sample autocovariance of x at lag k (divided by T, as in the DM statistic)."""
    x = np.asarray(x, dtype=float)
    xc = x - x.mean()
    T = len(x)
    return float(np.dot(xc[k:], xc[: T - k]) / T)


def long_run_variance(x, lags):
    """HAC estimate of the long-run variance of x with `lags` autocovariances.

    Equal weights (gamma_0 + 2 * sum gamma_k), as in Diebold and Mariano (1995).
    If that estimate is not positive, Bartlett (Newey-West) weights are used instead.
    """
    gammas = [_autocov(x, k) for k in range(lags + 1)]
    omega = gammas[0] + 2 * sum(gammas[1:])
    if omega <= 0:
        omega = gammas[0] + 2 * sum((1 - k / (lags + 1)) * gammas[k] for k in range(1, lags + 1))
    return omega


def dm_test(loss_model, loss_bench, h):
    """Diebold-Mariano test of equal predictive accuracy with the HLN correction.

    d_t = loss_model - loss_bench, so a negative statistic favours the model.
    Returns (statistic, two-sided p-value from t(T-1)).
    """
    d = np.asarray(loss_model, dtype=float) - np.asarray(loss_bench, dtype=float)
    T = len(d)
    if T < 2 or np.allclose(d, 0):
        return np.nan, np.nan
    omega = long_run_variance(d, h - 1)
    if omega <= 0:
        return np.nan, np.nan
    dm = d.mean() / np.sqrt(omega / T)
    hln = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    stat = dm * hln
    p = 2 * stats.t.sf(abs(stat), df=T - 1)
    return float(stat), float(p)


def clark_west_test(f_model, f_bench, actual, h):
    """Clark-West (2007) test for a model that nests the benchmark.

    f_t = e_bench^2 - [e_model^2 - (f_bench - f_model)^2]. H0: equal MSPE; H1: the model is
    more accurate, so the test is one-sided and a POSITIVE statistic favours the model.
    Returns (statistic, one-sided p-value from the normal distribution).
    """
    f_model, f_bench, actual = (np.asarray(a, dtype=float) for a in (f_model, f_bench, actual))
    adj = (actual - f_bench) ** 2 - ((actual - f_model) ** 2 - (f_bench - f_model) ** 2)
    T = len(adj)
    if T < 2 or np.allclose(adj, 0):
        return np.nan, np.nan
    omega = long_run_variance(adj, h - 1)
    if omega <= 0:
        return np.nan, np.nan
    stat = adj.mean() / np.sqrt(omega / T)
    return float(stat), float(stats.norm.sf(stat))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def wide_table(forecasts, h, models):
    """Forecasts in wide form (one column per model) plus `actual`, on common origins only.

    Every model is compared on the same origins: an origin where any model is missing is dropped.
    """
    rows = forecasts[(forecasts["h"] == h) & forecasts["model"].isin(models)]
    if rows.empty:
        raise ValueError(f"No forecasts for h = {h} and models {models}.")
    wide = rows.pivot_table(index="origin", columns="model", values="forecast", aggfunc="first")
    present = [m for m in models if m in wide.columns]
    wide = wide[present]
    actual = rows.groupby("origin")["actual"].first()
    wide["actual"] = actual
    return wide.dropna().sort_index()


def _race_models(race):
    if race == "mean":
        return config.MEAN_MODELS
    if race == "vol":
        return config.VOL_MODELS
    raise ValueError(f"race must be 'mean' or 'vol', not {race!r}")


def loss_series(forecasts, h, race, loss=None):
    """Per-origin losses of every model in `race` (DataFrame indexed by origin).

    Default loss: squared error (mean race) or QLIKE (volatility race), the DM losses.
    """
    models = _race_models(race)
    wide = wide_table(forecasts, h, models)
    if loss is None:
        loss = squared_error if race == "mean" else qlike
    present = [m for m in models if m in wide.columns]
    return pd.DataFrame({m: loss(wide[m], wide["actual"]) for m in present}, index=wide.index)


# ---------------------------------------------------------------------------
# Scoreboards
# ---------------------------------------------------------------------------
def scoreboard(forecasts, h, race):
    """Scoreboard of one race ("mean" or "vol") at horizon h, benchmark first.

    Mean race: model, RMSE, MAE, RMSE ratio, MAE ratio, DM stat, p-value, CW stat, CW p-value,
               and a final row "ols vs arima" (DM test between the two mean models).
    Vol race:  model, Var RMSE, QLIKE, Var RMSE ratio, QLIKE diff, DM stat, p-value.
    DM stat < 0 means the model beats the benchmark; CW stat > 0 means the same.
    """
    models = _race_models(race)
    bench = config.BENCHMARK[race]
    wide = wide_table(forecasts, h, models)
    if bench not in wide.columns:
        raise ValueError(f"The benchmark '{bench}' has no forecasts for h = {h}.")
    order = [bench] + [m for m in models if m in wide.columns and m != bench]
    a = wide["actual"]

    if race == "mean":
        se = {m: squared_error(wide[m], a) for m in order}
        rows = []
        for m in order:
            r = {"model": m, "RMSE": rmse(wide[m], a), "MAE": mae(wide[m], a)}
            if m == bench:
                r.update({"DM stat": np.nan, "p-value": np.nan, "CW stat": np.nan, "CW p-value": np.nan})
            else:
                r["DM stat"], r["p-value"] = dm_test(se[m], se[bench], h)
                r["CW stat"], r["CW p-value"] = clark_west_test(wide[m], wide[bench], a, h)
            rows.append(r)
        board = pd.DataFrame(rows)
        b = board.iloc[0]
        board.insert(3, "RMSE ratio", board["RMSE"] / b["RMSE"])
        board.insert(4, "MAE ratio", board["MAE"] / b["MAE"])
        if {"ols", "arima"} <= set(order):
            stat, p = dm_test(se["ols"], se["arima"], h)
            pair = {c: np.nan for c in board.columns}
            pair.update({"model": "ols vs arima", "DM stat": stat, "p-value": p})
            board = pd.concat([board, pd.DataFrame([pair])], ignore_index=True)
        return board

    ql = {m: qlike(wide[m], a) for m in order}
    rows = []
    for m in order:
        r = {"model": m, "Var RMSE": rmse(wide[m], a), "QLIKE": float(np.mean(ql[m]))}
        if m == bench:
            r.update({"DM stat": np.nan, "p-value": np.nan})
        else:
            r["DM stat"], r["p-value"] = dm_test(ql[m], ql[bench], h)
        rows.append(r)
    board = pd.DataFrame(rows)
    b = board.iloc[0]
    board.insert(3, "Var RMSE ratio", board["Var RMSE"] / b["Var RMSE"])
    board.insert(4, "QLIKE diff", board["QLIKE"] - b["QLIKE"])
    return board


# ---------------------------------------------------------------------------
# Further tests (report section 5.3)
# ---------------------------------------------------------------------------
def mincer_zarnowitz(forecast, actual, h):
    """Regression actual = a + b * forecast + u with HAC errors; Wald test of a = 0 and b = 1.

    Returns a dict with a, b, their HAC standard errors, R^2, the Wald statistic and p-value.
    A constant forecast (e.g. the zero benchmark) cannot be tested and returns NaN.
    """
    f = np.asarray(forecast, dtype=float)
    y = np.asarray(actual, dtype=float)
    out = {"a": np.nan, "se(a)": np.nan, "b": np.nan, "se(b)": np.nan, "R2": np.nan,
           "Wald stat": np.nan, "Wald p-value": np.nan}
    if np.std(f) == 0:
        return out
    res = sm.OLS(y, sm.add_constant(f)).fit(cov_type="HAC", cov_kwds={"maxlags": max(1, h - 1)})
    wald = res.wald_test((np.eye(2), np.array([0.0, 1.0])), scalar=True, use_f=False)
    out.update({"a": res.params[0], "se(a)": res.bse[0], "b": res.params[1], "se(b)": res.bse[1],
                "R2": res.rsquared, "Wald stat": float(wald.statistic), "Wald p-value": float(wald.pvalue)})
    return out


def pesaran_timmermann(forecast, actual):
    """Pesaran-Timmermann (1992) direction-of-change test.

    H0: the sign of the forecast is independent of the sign of the outcome.
    Returns (hit rate, statistic, one-sided p-value). NaN if the forecast never changes sign.
    """
    f = np.asarray(forecast, dtype=float) > 0
    y = np.asarray(actual, dtype=float) > 0
    T = len(y)
    hit = float(np.mean(f == y))
    py, px = y.mean(), f.mean()
    p_star = py * px + (1 - py) * (1 - px)
    var_hit = p_star * (1 - p_star) / T
    var_star = ((2 * py - 1) ** 2 * px * (1 - px) / T + (2 * px - 1) ** 2 * py * (1 - py) / T
                + 4 * py * px * (1 - py) * (1 - px) / T ** 2)
    if px in (0, 1) or var_hit - var_star <= 0:
        return hit, np.nan, np.nan
    stat = (hit - p_star) / np.sqrt(var_hit - var_star)
    return hit, float(stat), float(stats.norm.sf(stat))


def further_tests(forecasts, h, race):
    """Mincer-Zarnowitz for every model; for the mean race also the direction-of-change test."""
    models = _race_models(race)
    wide = wide_table(forecasts, h, models)
    rows = []
    for m in [m for m in models if m in wide.columns]:
        r = {"model": m, **mincer_zarnowitz(wide[m], wide["actual"], h)}
        if race == "mean":
            r["Hit rate"], r["PT stat"], r["PT p-value"] = pesaran_timmermann(wide[m], wide["actual"])
        rows.append(r)
    return pd.DataFrame(rows)


def cumulative_loss_diff(forecasts, h, race):
    """Cumulative (benchmark loss - model loss) over time, one column per non-benchmark model.

    A rising line means the model is gaining on the benchmark (the curve is -sum d_t).
    """
    losses = loss_series(forecasts, h, race)
    bench = config.BENCHMARK[race]
    others = [m for m in losses.columns if m != bench]
    return pd.DataFrame({m: (losses[bench] - losses[m]).cumsum() for m in others}, index=losses.index)
