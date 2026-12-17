# The Forecasting Horserace: USD/JPY

FIN41660 Financial Econometrics · Group project

Lucy Ren (26100749) · Nguyen Minh Thu (26113381) · Quynh Nga Nguyen (26110780) · Diep Anh Bui (26115983)

**Live app:** https://fin41660-usdjpy-horserace.onrender.com/ (free hosting: the first visit after a quiet period can take about a minute to load)

## Summary

We forecast daily USD/JPY returns and their variance out of sample, from March 2020 to November 2026, one and five days ahead. No mean model beats the random walk: every RMSE ratio is above one, and no difference is significant. In the volatility race GARCH(1,1)-t has the lowest QLIKE at both horizons, but its gain over the 60-day rolling variance is not significant. The full analysis is in the report; this repository holds the code and the app.

## Requirements

- Python 3.14 (tested with Python 3.14.3 on Windows 11)
- The packages in `requirements.txt`
- Apart from installing the packages, no internet connection is needed: the data are included as a dated snapshot in `data/`.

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

Runtime of the full run: one to two minutes on a Windows 11 laptop. The script loads `data/usdjpy_snapshot.csv`, computes the descriptive statistics of returns (`core/descriptive.py`), writes the estimation-window tables of the models, the figure of the price, returns and ACF of squared returns (`core/make_fig24.py`) and the residual diagnostics table (`core/make_diagnostics_table.py`), re-estimates every model along the rolling window, writes `outputs/forecasts.csv`, and prints the scoreboards and further tests of both races for h = 1 and h = 5 and the robustness checks at h = 1 (`outputs/robustness_h1.csv`, `outputs/garch_gain_h1.csv`); the figures are saved to `outputs/figures/` (PNG if `kaleido` is installed, otherwise HTML). These are the numbers shown in the app and in the report.

## Run the app

```bash
streamlit run app.py
```

The dashboard opens in the browser at `http://localhost:8501`. The sidebar sets the forecast horizon and the length of the evaluation window; all tables and charts update. Tabs: Overview, Data, Models, Mean race, Volatility race, and Beat the model, a ten-round game in which you forecast the next day's return against the models.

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
  descriptive.py       Descriptive statistics and ADF tests (estimation window)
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
