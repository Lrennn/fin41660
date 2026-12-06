import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.arima.model import ARIMA

from core import config
from core.data import load_data
from core.models_mean import fit_mean, ARIMA_ORDER

# 1. Load dataset and slice the 75% estimation window
data = load_data()
n_est = config.n_estimation(len(data))
est = data.iloc[:n_est].copy()

# 2. Fit OLS (h=1) and the selected ARIMA (ARIMA_ORDER in core/models_mean.py) on the estimation window
ols_fit = fit_mean("ols", est, h=1)
arima_fit = ARIMA(est["r"], order=ARIMA_ORDER).fit()
arima_name = "ARIMA({},{},{})".format(*ARIMA_ORDER)

rows = []

def add_diagnostics(series_label, section, series_for_arch, series_for_lb):
    arch_stat, arch_p, _, _ = het_arch(series_for_arch, nlags=5)
    lb_df = acorr_ljungbox(series_for_lb, lags=[5, 10], return_df=True)
    rows.append({
        "Section": section,
        "Series": series_label,
        "ARCH_LM_5_Stat": round(float(arch_stat), 4),
        "ARCH_LM_5_pvalue": f"{arch_p:.4e}",
        "LjungBox_5_Stat": round(float(lb_df.loc[5, "lb_stat"]), 4),
        "LjungBox_5_pvalue": round(float(lb_df.loc[5, "lb_pvalue"]), 4),
        "LjungBox_10_Stat": round(float(lb_df.loc[10, "lb_stat"]), 4),
        "LjungBox_10_pvalue": round(float(lb_df.loc[10, "lb_pvalue"]), 4),
    })

# Section 2.4: Volatility clustering on raw returns r_t and squared returns r_t^2
add_diagnostics("Log Returns (r_t / r_t^2)", "2.4", est["r"], est["r"] ** 2)

# Section 3.1: OLS residuals
add_diagnostics("OLS Residuals", "3.1", ols_fit.resid, ols_fit.resid)

# Section 3.2: residuals of the selected ARIMA
add_diagnostics(f"{arima_name} Residuals", "3.2", arima_fit.resid, arima_fit.resid)

diag_df = pd.DataFrame(rows)
config.OUTPUTS.mkdir(exist_ok=True)
out_path = config.OUTPUTS / "diagnostic_tests.csv"
diag_df.to_csv(out_path, index=False)

print("=== SAVED DIAGNOSTIC TESTS TABLE ===")
print(diag_df.to_string(index=False))