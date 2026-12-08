"""Descriptive statistics of returns on the estimation window.

Run on its own:  python -m core.descriptive
"""

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import adfuller

from core import config
from core.data import load_data


def table1(data):
    """Return the descriptive statistics as a DataFrame with columns Statistic and Value."""
    est = data.iloc[: config.n_estimation(len(data))]
    r = est["r"]
    jb = stats.jarque_bera(r)
    adf_r = adfuller(r, autolag="AIC")
    adf_level = adfuller(np.log(est["DEXJPUS"]), autolag="AIC")
    rows = [
        ("Sample", f"{est.index[0].date()} to {est.index[-1].date()}"),
        ("Observations", f"{len(r)}"),
        ("Mean (%)", f"{r.mean():.4f}"),
        ("Standard deviation (%)", f"{r.std():.4f}"),
        ("Skewness", f"{r.skew():.3f}"),
        ("Excess kurtosis", f"{r.kurt():.3f}"),
        ("Jarque-Bera statistic (p-value)", f"{jb.statistic:.1f} ({jb.pvalue:.4f})"),
        ("ADF on returns: statistic (p-value)", f"{adf_r[0]:.2f} ({adf_r[1]:.4f})"),
        ("ADF on log level: statistic (p-value)", f"{adf_level[0]:.2f} ({adf_level[1]:.4f})"),
    ]
    return pd.DataFrame(rows, columns=["Statistic", "Value"])


def save_table1(data):
    """Compute the descriptive statistics, save them to outputs/table1.csv and return them."""
    t1 = table1(data)
    config.OUTPUTS.mkdir(exist_ok=True)
    t1.to_csv(config.OUTPUTS / "table1.csv", index=False)
    return t1


if __name__ == "__main__":
    print(save_table1(load_data()).to_string(index=False))
