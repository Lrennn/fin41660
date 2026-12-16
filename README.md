# The Forecasting Horserace: USD/JPY

FIN41660 Financial Econometrics · Group project · [fill in: group name or number]

[fill in: Name 1] · [fill in: Name 2] · [fill in: Name 3] · [fill in: Name 4]

## Summary

We forecast daily USD/JPY returns and their volatility out of sample. OLS with lagged regressors (change in the US 2-year yield, change in the VIX) and ARIMA compete with a random-walk and a historical-mean benchmark in the mean race; GARCH competes with a rolling-variance and an EWMA benchmark in the volatility race. Forecasts are compared with RMSE, MAE, QLIKE, loss ratios and Diebold–Mariano tests. [fill in: one sentence with the main finding.]

## Requirements

- Python 3.14 (tested with Python 3.14.3 on Windows 11)
- The packages in `requirements.txt`
- No internet connection is needed: the data are included as a dated snapshot in `data/`.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
```

## Reproduce all results

```bash
python reproduce.py            # full run
python reproduce.py --eval     # only re-evaluate the saved outputs/forecasts.csv (a few seconds)
```

Runtime of the full run: one to two minutes on a Windows 11 laptop. The script loads `data/usdjpy_snapshot.csv`, computes the descriptive statistics of returns (`core/descriptive.py`), writes the estimation-window tables of the models, the figure of the price, returns and ACF of squared returns (`core/make_fig24.py`) and the residual diagnostics table (`core/make_diagnostics_table.py`), re-estimates every model along the rolling window, writes `outputs/forecasts.csv`, and prints the scoreboards and further tests of both races for h = 1 and h = 5 and the robustness checks at h = 1 (`outputs/robustness_h1.csv`, `outputs/garch_gain_h1.csv`); the figures are saved to `outputs/figures/` (PNG if `kaleido` is installed, otherwise HTML). These are the numbers shown in the app and in Tables [fill in] of the report.

## Run the app

```bash
streamlit run app.py
```

The dashboard opens in the browser at `http://localhost:8501`. The sidebar sets the forecast horizon and the length of the evaluation window; all tables and charts update.

## Data

| Series | Description | Source |
|---|---|---|
| `DEXJPUS` | Japanese yen per US dollar, noon buying rate in New York | [FRED](https://fred.stlouisfed.org/series/DEXJPUS) |
| `DGS2` | US Treasury 2-year constant-maturity yield (%) | [FRED](https://fred.stlouisfed.org/series/DGS2) |
| `VIXCLS` | CBOE Volatility Index | [FRED](https://fred.stlouisfed.org/series/VIXCLS) |

- Sample: 2000-01-05 to 2026-11-20, 6,700 trading days; retrieved on 2026-11-30 (see `data/SOURCE.txt`).
- Days on which any series is missing are dropped rather than forward-filled: 313 days, listed in `data/dropped_days.csv`.
- Returns are $r_t = 100\,\ln(S_t / S_{t-1})$. The regressors are dated $t-1$, because the exchange rate is fixed at noon in New York, before US markets close.
- To rebuild the snapshot from FRED: `python -m core.data`. This can change the numbers if FRED has revised the data.

## Forecast design

- Estimation window: first 75% of the sample (2000-01-05 to 2020-02-28, 5,025 days); all model choices use this window only.
- Evaluation window: last 25% (2020-03-02 to 2026-11-20, 1,675 forecasts at h = 1).
- Scheme: rolling window of the last 1,000 days; models are re-estimated every 20 origins, and in between the last estimates are kept while the data window moves forward one day at a time.
- Horizons: h = 1 and h = 5. The five-day mean target is the cumulative log return $r_{t+1} + \dots + r_{t+5}$; the variance proxy is the sum of squared returns $r_{t+1}^2 + \dots + r_{t+5}^2$; 1,671 forecasts at h = 5.
- Models: OLS on the lagged regressors (estimated directly for each horizon); ARIMA(0,0,1), the lowest AIC among the ARMA(p, q) fits with p, q ≤ 3 that converge on the estimation window; GARCH(1,1) with Student-t errors, chosen by BIC on the estimation window.
- Benchmarks: zero return and historical mean (mean race); 60-day rolling variance and EWMA with λ = 0.94 (volatility race).
- Evaluation: RMSE, MAE, variance RMSE and QLIKE; loss ratios (QLIKE as a difference, because it can be negative); Diebold–Mariano tests with HAC variance (h − 1 lags) and the Harvey–Leybourne–Newbold correction; the Clark–West test for the nested mean models; Mincer–Zarnowitz regressions and the Pesaran–Timmermann direction test. All implemented in `core/evaluation.py`.

## Project structure

```text
app.py                 Streamlit dashboard
reproduce.py           Rebuilds every number from the data snapshot
requirements.txt       Package versions
.streamlit/config.toml App colour theme
core/
  config.py            Sample, file paths, model names, forecast design
  data.py              Data retrieval, cleaning, returns and lagged regressors
  descriptive.py       Descriptive statistics and ADF tests of returns
  models_mean.py       OLS, ARIMA and mean benchmarks
  models_vol.py        GARCH and variance benchmarks
  forecast.py          Rolling forecast loop
  evaluation.py        Losses, loss ratios, Diebold–Mariano tests, scoreboards
  plots.py             Figures for the app and the report
  make_fig24.py        Figure of the price, returns and ACF of squared returns; run by reproduce.py
  make_diagnostics_table.py  Residual diagnostics of returns, OLS and ARIMA; run by reproduce.py
data/                  Data snapshot, dropped days, source note
outputs/               Results only: forecasts, scoreboards and tables written by the code
  figures/             Report figures written by reproduce.py
```

## Code reuse and AI use

Adapted code: [fill in: "none", or the source of each adapted piece of code].
Our use of AI tools is described in Appendix B of the report.
