# --- DELETE BEFORE SUBMISSION ------------------------------------------------
# Variance models for the volatility race: roll_var, ewma, garch (config.VOL_MODELS).
# core/forecast.py will call two functions defined here:
#   fit_vol(model, train, h)             -> fitted object
#   predict_vol(model, fitted, train, h) -> one float: variance forecast of the h-day target
# Forecasts are variances of r (squared percent).
# Choose the GARCH specification by BIC on the estimation window only, then keep it fixed.
# -----------------------------------------------------------------------------

"""Variance models for the volatility race: roll_var, ewma, garch (config.VOL_MODELS).

core/forecast.py calls two functions defined here:
    fit_vol(model, train, h)             -> fitted object (None for models with no parameters)
    predict_vol(model, fitted, train, h) -> one float: forecast of the h-day variance target

Target convention (same as core/models_mean.py): the h-day target is cumulative,
so the variance target from origin t is  r_{t+1}^2 + ... + r_{t+h}^2  and the
forecast is  sigma^2_{t+1|t} + ... + sigma^2_{t+h|t}.  Units: returns in %, so
variances are in squared percent.

The GARCH specification is chosen once by BIC on the estimation window
(run `python -m core.models_vol`) and then kept fixed in GARCH_SPEC.
"""

import warnings

import numpy as np
import pandas as pd
from arch import arch_model

from core import config

# ===========================================================================
# REPORT 4.3 · BENCHMARKS: settings (60-day rolling variance, EWMA lambda = 0.94)
# ===========================================================================
ROLL_WINDOW = getattr(config, "ROLL_VAR_WINDOW", 60)   # days in the rolling-variance benchmark
EWMA_LAMBDA = getattr(config, "EWMA_LAMBDA", 0.94)     # RiskMetrics decay factor
SIM_PATHS = 1000                                       # simulated paths for EGARCH forecasts, h > 1
SIM_SEED = 41660                                       # fixed seed: reproducible simulations

# ===========================================================================
# REPORT 3.3 · GARCH: the six candidates and the fixed specification
# ===========================================================================
# The six candidates compared by BIC: 3 variance equations x 2 error distributions.
GARCH_CANDIDATES = {
    "GARCH(1,1)-N":  dict(vol="GARCH",  p=1, o=0, q=1, dist="normal"),
    "GARCH(1,1)-t":  dict(vol="GARCH",  p=1, o=0, q=1, dist="t"),
    "GJR(1,1,1)-N":  dict(vol="GARCH",  p=1, o=1, q=1, dist="normal"),
    "GJR(1,1,1)-t":  dict(vol="GARCH",  p=1, o=1, q=1, dist="t"),
    "EGARCH(1,1)-N": dict(vol="EGARCH", p=1, o=1, q=1, dist="normal"),
    "EGARCH(1,1)-t": dict(vol="EGARCH", p=1, o=1, q=1, dist="t"),
}

# Fixed specification. Set it to the name printed by `python -m core.models_vol`
# (lowest BIC on the estimation window). The script warns if the two differ.
GARCH_NAME = "GARCH(1,1)-t"
GARCH_SPEC = GARCH_CANDIDATES[GARCH_NAME]


# ===========================================================================
# Helpers (used by 3.3 and 4.2)
# ===========================================================================
def _returns(train):
    """Return the % returns in the window as a clean numpy array."""
    r = train["r"] if isinstance(train, pd.DataFrame) else train
    return np.asarray(pd.Series(r).dropna(), dtype=float)


def _garch_model(r, spec=None):
    """Build (not estimate) the zero-mean GARCH-family model for returns r."""
    return arch_model(r, mean="Zero", rescale=False, **(spec or GARCH_SPEC))


def _fit_garch(r, spec=None):
    """Estimate by maximum likelihood; silence optimiser chatter but flag failures."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = _garch_model(r, spec).fit(disp="off", show_warning=False)
    if res.convergence_flag != 0:
        warnings.warn(f"GARCH optimiser did not converge (flag {res.convergence_flag}); "
                      "the estimates for this window may be unreliable.")
    return res

# ===========================================================================

def fit_vol(model, train, h=1):
    """Estimate a variance model on `train` (data up to and including the origin)."""
    if model in ("roll_var", "ewma"):
        return None                      # nothing to estimate
    if model == "garch":
        # [3.3] maximum likelihood; [4.2] called only on refit days (every REFIT_EVERY origins)
        return _fit_garch(_returns(train))
    raise ValueError(f"Unknown volatility model: {model}")


def predict_vol(model, fitted, train, h=1):
    """Forecast the cumulative h-day variance from the last date in `train`."""
    r = _returns(train)

    # [4.3] Benchmark 1: 60-day rolling variance
    if model == "roll_var":
        # zero-mean variance of the last ROLL_WINDOW days; flat over the horizon
        one_day = np.mean(r[-ROLL_WINDOW:] ** 2)
        return float(h * one_day)

    # [4.3] Benchmark 2: EWMA (RiskMetrics)
    if model == "ewma":
        # sigma2_{t+1} = lambda * sigma2_t + (1 - lambda) * r_t^2; flat over the horizon
        s2 = pd.Series(r ** 2).ewm(alpha=1 - EWMA_LAMBDA, adjust=False).mean().iloc[-1]
        return float(h * s2)

    # [3.3] GARCH forecast; [4.2] update between refits and sum over the h-day horizon
    if model == "garch":
        # old parameters, newest data: the "update" step between refits
        # EGARCH has no analytic forecast beyond one step: simulate, with a fixed seed so
        # that reproduce.py gives the same numbers on every run.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = _garch_model(r).fix(fitted.params)
            if GARCH_SPEC["vol"] == "EGARCH" and h > 1:
                # draws from the model's own error distribution (normal or t with the
                # estimated nu), seeded afresh at every origin
                dist = type(res.model.distribution)(seed=SIM_SEED)
                shape = np.asarray(fitted.params)[len(fitted.params) - dist.num_params:]
                kwargs = dict(method="simulation", simulations=SIM_PATHS,
                              rng=dist.simulate(shape))
            else:
                kwargs = dict(method="analytic")
            path = res.forecast(horizon=h, **kwargs).variance.iloc[-1]   # sigma2_{t+1|t} ... sigma2_{t+h|t}
        return float(np.sum(path))

    raise ValueError(f"Unknown volatility model: {model}")


# ===========================================================================
# REPORT 3.3 · MODEL CHOICE BY BIC AND DIAGNOSTICS (estimation window only)
# ===========================================================================
def select_garch_spec(est_r):
    """Fit the six candidates on the estimation window; rank them by BIC."""
    rows = []
    for name, spec in GARCH_CANDIDATES.items():
        try:
            res = _fit_garch(est_r, spec)
            rows.append({"model": name, "k": len(res.params), "loglik": res.loglikelihood,
                         "AIC": res.aic, "BIC": res.bic, "converged": res.convergence_flag == 0})
        except Exception as err:          # keep going, but say which one failed
            print(f"  {name} failed: {err}")
    table = pd.DataFrame(rows).sort_values("BIC").reset_index(drop=True)
    return table.loc[0, "model"], table


def persistence(params, spec):
    """alpha + beta (+ gamma/2 for GJR); beta for EGARCH."""
    a, b = params.get("alpha[1]", 0.0), params.get("beta[1]", 0.0)
    if spec["vol"] == "EGARCH":
        return b
    return a + b + 0.5 * params.get("gamma[1]", 0.0) * (spec["o"] > 0)


def run_estimation_diagnostics():
    """Print and save everything section 3.3 of the report needs."""
    from scipy import stats
    from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
    from core.data import load_data

    data = load_data()
    n_est = config.n_estimation(len(data))          # [4.1] estimation window = first 75%
    est_r = _returns(data.iloc[:n_est])
    config.OUTPUTS.mkdir(exist_ok=True)
    print(f"Estimation window: {data.index[0].date()} to {data.index[n_est - 1].date()} "
          f"({n_est} days)\n")

    # 1. Choose the specification by BIC
    best, table = select_garch_spec(est_r)
    print("=== SECTION 3.3: GARCH SPECIFICATION BY BIC (lower is better) ===")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    table.to_csv(config.OUTPUTS / "garch_selection.csv", index=False)
    if best != GARCH_NAME:
        print(f"\n*** BIC chooses {best}, but GARCH_NAME = {GARCH_NAME}. "
              f"Set GARCH_NAME = \"{best}\" in core/models_vol.py and rerun. ***")

    # 2. Estimates of the fixed specification
    res = _fit_garch(est_r, GARCH_SPEC)
    print(f"\n=== SELECTED MODEL: {GARCH_NAME} (zero mean) ===")
    print(res.summary())
    coef = pd.DataFrame({"Parameter": res.params.index, "Coef": res.params.values,
                         "Std_Err": res.std_err.values, "t_stat": res.tvalues.values,
                         "p_value": res.pvalues.values})
    coef.to_csv(config.OUTPUTS / "garch_coefficients.csv", index=False)

    pers = persistence(res.params, GARCH_SPEC)
    half_life = np.log(0.5) / np.log(pers) if 0 < pers < 1 else np.inf
    summary = {"persistence": pers, "half_life_days": half_life,
               "sample_variance": float(np.var(est_r))}
    if GARCH_SPEC["vol"] == "GARCH" and pers < 1:
        summary["long_run_variance"] = res.params["omega"] / (1 - pers)
        summary["long_run_daily_vol_pct"] = np.sqrt(summary["long_run_variance"])
        summary["long_run_annual_vol_pct"] = np.sqrt(252 * summary["long_run_variance"])
    print("\nKey numbers:")
    for k, v in summary.items():
        print(f"  {k:26s} {v:.4f}")

    # 3. Diagnostics on standardised residuals z = eps / sigma
    z = pd.Series(np.asarray(res.std_resid)).dropna()
    lb_z = acorr_ljungbox(z, lags=[5, 10], return_df=True)
    lb_z2 = acorr_ljungbox(z ** 2, lags=[5, 10], return_df=True)
    lm_stat, lm_p, _, _ = het_arch(z, nlags=5)
    jb = stats.jarque_bera(z)
    print("\n=== DIAGNOSTICS ON STANDARDISED RESIDUALS ===")
    print("Ljung-Box on z (no autocorrelation left in the mean):\n", lb_z)
    print("Ljung-Box on z^2 (no volatility clustering left):\n", lb_z2)
    print(f"ARCH-LM (5 lags) on z: stat = {lm_stat:.4f}, p-value = {lm_p:.4f}")
    print(f"Jarque-Bera on z: stat = {jb.statistic:.2f}, p-value = {jb.pvalue:.4g} "
          f"(kurtosis {stats.kurtosis(z, fisher=False):.2f})")
    diag = pd.DataFrame([
        {"test": "Ljung-Box z (5)",   "stat": lb_z.iloc[0, 0],  "p_value": lb_z.iloc[0, 1]},
        {"test": "Ljung-Box z (10)",  "stat": lb_z.iloc[1, 0],  "p_value": lb_z.iloc[1, 1]},
        {"test": "Ljung-Box z2 (5)",  "stat": lb_z2.iloc[0, 0], "p_value": lb_z2.iloc[0, 1]},
        {"test": "Ljung-Box z2 (10)", "stat": lb_z2.iloc[1, 0], "p_value": lb_z2.iloc[1, 1]},
        {"test": "ARCH-LM z (5)",     "stat": lm_stat,          "p_value": lm_p},
        {"test": "Jarque-Bera z",     "stat": jb.statistic,     "p_value": jb.pvalue},
    ] + [{"test": k, "stat": v, "p_value": np.nan} for k, v in summary.items()])
    diag.to_csv(config.OUTPUTS / "garch_diagnostics.csv", index=False)


if __name__ == "__main__":
    run_estimation_diagnostics()