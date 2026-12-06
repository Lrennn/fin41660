# --- DELETE BEFORE SUBMISSION ------------------------------------------------
# Mean models for the mean race: zero, hist_mean, ols, arima (config.MEAN_MODELS).
# core/forecast.py will call two functions defined here:
#   fit_mean(model, train, h)            -> fitted object
#   predict_mean(model, fitted, train, h) -> one float: forecast of the h-day target
# `train` = prepared data up to and including the forecast origin.
# Choose the ARIMA order on the estimation window only, then keep it fixed.
# -----------------------------------------------------------------------------

"""Mean models for the mean race: zero, hist_mean, ols, arima (config.MEAN_MODELS)."""

import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.arima.model import ARIMA

from core import config
from core.data import load_data

warnings.filterwarnings("ignore")

# Fixed ARIMA order: lowest AIC among the candidates whose ML estimation converged, on the
# estimation window (first 75% of the sample). AIC targets forecast accuracy; BIC selects
# (0, 0, 0), a constant mean that would duplicate the historical-mean benchmark. The lowest
# AIC overall, ARMA(2, 3), does not converge and has near-cancelling AR and MA roots on the
# unit circle, so it is excluded. arima_selection.csv reports AIC, BIC and convergence.
ARIMA_ORDER = (0, 0, 1)


def select_arima_order(est_r, max_p=3, max_q=3):
    """Select the ARMA(p, 0, q) order with the lowest AIC among converged fits on the estimation window."""
    results = []
    for p in range(max_p + 1):
        for q in range(max_q + 1):
            try:
                res = ARIMA(est_r, order=(p, 0, q)).fit()
                results.append({"p": p, "d": 0, "q": q, "AIC": res.aic, "BIC": res.bic,
                                "converged": bool(res.mle_retvals.get("converged", True))})
            except Exception:
                continue
    ic_df = pd.DataFrame(results).sort_values("AIC").reset_index(drop=True)
    best = ic_df[ic_df["converged"]].iloc[0]
    return (int(best["p"]), 0, int(best["q"])), ic_df


def _build_h_step_target(r_series, h):
    """Construct the cumulative h-day return target aligned with forecast origin t."""
    if h == 1:
        return r_series.shift(-1)
    return r_series.iloc[::-1].rolling(h).sum().iloc[::-1].shift(-1)


def fit_mean(model, train, h=1):
    """Estimate a mean forecasting model on `train` (including the origin row)."""
    if model == "zero":
        return 0.0

    if model == "hist_mean":
        return float(h * train["r"].mean())

    if model == "ols":
        y_target = _build_h_step_target(train["r"], h)
        X = sm.add_constant(train[["dy2", "dvix"]], has_constant="add")
        # Drop the last h rows where future target values are unavailable
        valid = y_target.notna() & X.notna().all(axis=1)
        return sm.OLS(y_target[valid], X[valid]).fit(
            cov_type="HAC", cov_kwds={"maxlags": max(1, h)}
        )

    if model == "arima":
        r_clean = train["r"].dropna().values
        return ARIMA(r_clean, order=ARIMA_ORDER).fit()

    raise ValueError(f"Unknown mean model: {model}")


def predict_mean(model, fitted, train, h=1):
    """Return a single float forecast for the cumulative h-day return from origin t."""
    if model == "zero":
        return 0.0

    if model == "hist_mean":
        return float(h * train["r"].mean())

    if model == "ols":
        x_last = train[["dy2", "dvix"]].iloc[[-1]]
        X_pred = sm.add_constant(x_last, has_constant="add")
        X_pred = X_pred[fitted.model.exog_names]
        return float(fitted.predict(X_pred).iloc[0])

    if model == "arima":
        r_clean = train["r"].dropna().values
        if len(r_clean) != fitted.nobs:
            updated = fitted.apply(r_clean)
            fc = updated.forecast(steps=h)
        else:
            fc = fitted.forecast(steps=h)
        return float(np.sum(fc))

    raise ValueError(f"Unknown mean model: {model}")


def run_estimation_diagnostics():
    """Run in-sample estimation and residual diagnostics on the 75% estimation window."""
    data = load_data()
    n_est = config.n_estimation(len(data))
    est = data.iloc[:n_est].copy()

    config.OUTPUTS.mkdir(exist_ok=True)
    print(f"Estimation window: {est.index[0].date()} to {est.index[-1].date()} ({len(est)} days)\n")

    # 1. Volatility clustering diagnostics (Section 2.4)
    arch_r = het_arch(est["r"], nlags=5)
    lb_r2 = acorr_ljungbox(est["r"] ** 2, lags=[5, 10], return_df=True)
    print("=== SECTION 2.4: VOLATILITY CLUSTERING DIAGNOSTICS ===")
    print(f"ARCH-LM test (5 lags) on r_t: stat = {arch_r[0]:.4f}, p-value = {arch_r[1]:.4e}")
    print("Ljung-Box on squared returns (r_t^2):\n", lb_r2, "\n")

    # 2. OLS estimation with HAC standard errors (Section 3.1)
    ols_fit = fit_mean("ols", est, h=1)
    print("=== SECTION 3.1: OLS WITH LAGGED REGRESSORS (HAC SE) ===")
    print(ols_fit.summary())
    ols_lb = acorr_ljungbox(ols_fit.resid, lags=[5, 10], return_df=True)
    ols_arch = het_arch(ols_fit.resid, nlags=5)
    print("OLS Residual Ljung-Box:\n", ols_lb)
    print(f"OLS Residual ARCH-LM (5 lags): stat = {ols_arch[0]:.4f}, p-value = {ols_arch[1]:.4e}\n")

    pd.DataFrame({
        "Variable": ols_fit.params.index,
        "Coef": ols_fit.params.values,
        "HAC_SE": ols_fit.bse.values,
        "t_stat": ols_fit.tvalues.values,
        "p_value": ols_fit.pvalues.values,
    }).to_csv(config.OUTPUTS / "ols_coefficients.csv", index=False)

    # 3. ARIMA order selection by AIC and residual diagnostics (Section 3.2)
    best_order, ic_df = select_arima_order(est["r"], max_p=3, max_q=3)
    print("=== SECTION 3.2: ARIMA ORDER SELECTION (TOP BY AIC) ===")
    print(ic_df.head(6).to_string(index=False))
    ic_df.to_csv(config.OUTPUTS / "arima_selection.csv", index=False)

    arima_fit = ARIMA(est["r"], order=best_order).fit()
    print(f"\n=== SELECTED MODEL: ARIMA{best_order} ===")
    print(arima_fit.summary())
    arima_lb = acorr_ljungbox(arima_fit.resid, lags=[5, 10], return_df=True)
    arima_arch = het_arch(arima_fit.resid, nlags=5)
    print("ARIMA Residual Ljung-Box:\n", arima_lb)
    print(f"ARIMA Residual ARCH-LM (5 lags): stat = {arima_arch[0]:.4f}, p-value = {arima_arch[1]:.4e}\n")

    pd.DataFrame({
        "Parameter": arima_fit.param_names,
        "Coef": arima_fit.params.values,
        "Std_Err": arima_fit.bse.values,
        "z_stat": arima_fit.tvalues.values,
        "p_value": arima_fit.pvalues.values,
    }).to_csv(config.OUTPUTS / "arima_coefficients.csv", index=False)


if __name__ == "__main__":
    run_estimation_diagnostics()
