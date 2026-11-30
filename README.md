<!-- DELETE BEFORE SUBMISSION: replace every [fill in] below, then delete this line. -->

# The Forecasting Horserace: USD/JPY

FIN41660 Financial Econometrics · Group project · [fill in: group name or number]

[fill in: Name 1] · [fill in: Name 2] · [fill in: Name 3] · [fill in: Name 4]

## Summary

We forecast daily USD/JPY returns and their volatility out of sample. OLS with lagged regressors (change in the US 2-year yield, change in the VIX) and ARIMA compete with a random-walk and a historical-mean benchmark in the mean race; GARCH competes with a rolling-variance and an EWMA benchmark in the volatility race. Forecasts are compared with RMSE, MAE, QLIKE, loss ratios and Diebold–Mariano tests. [fill in: one sentence with the main finding.]

## Requirements

- Python 3.14 (tested on [fill in: operating system])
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
python reproduce.py
```

Runtime: about [fill in] minutes on [fill in: computer]. The script loads `data/usdjpy_snapshot.csv`, computes Table 1, re-estimates every model at every forecast origin, writes `outputs/forecasts.csv`, and prints the scoreboards of both races for h = 1 and h = 5. These are the numbers shown in the app and in Tables [fill in] of the report.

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

- Sample: [fill in: first date] to [fill in: last date], [fill in] trading days; retrieved on [fill in: date] (see `data/SOURCE.txt`).
- Days on which any series is missing are dropped rather than forward-filled: [fill in] days, listed in `data/dropped_days.csv`.
- Returns are $r_t = 100\,\ln(S_t / S_{t-1})$. The regressors are dated $t-1$, because the exchange rate is fixed at noon in New York, before US markets close.
- To rebuild the snapshot from FRED: `python -m core.data`. This can change the numbers if FRED has revised the data.

## Forecast design

- Estimation window: first 75% of the sample ([fill in: dates]); all model choices use this window only.
- Evaluation window: last 25% ([fill in: dates], [fill in] forecasts at h = 1).
- Scheme: [fill in: rolling window of N days / expanding window], re-estimated every [fill in] days.
- Horizons: h = 1 and h = 5 ([fill in: definition of the five-day target]).
- Benchmarks: zero return and historical mean (mean race); 60-day rolling variance and EWMA with λ = 0.94 (volatility race).
- Evaluation: RMSE, MAE, QLIKE, loss ratios, and Diebold–Mariano tests with HAC variance (h − 1 lags) and the Harvey–Leybourne–Newbold correction, implemented in `core/evaluation.py`.

## Project structure

```text
app.py                 Streamlit dashboard
reproduce.py           Rebuilds every number from the data snapshot
requirements.txt       Package versions
.streamlit/config.toml App colour theme
core/
  config.py            Sample, file paths, model names, forecast design
  data.py              Data retrieval, cleaning, returns and lagged regressors
  descriptive.py       Table 1: descriptive statistics and ADF tests
  models_mean.py       OLS, ARIMA and mean benchmarks
  models_vol.py        GARCH and variance benchmarks
  forecast.py          Rolling forecast loop
  evaluation.py        Losses, loss ratios, Diebold–Mariano tests, scoreboards
  plots.py             Figures for the app and the report
data/                  Data snapshot, dropped days, source note
outputs/               Forecasts, scoreboards and tables written by the code
```

## Code reuse and AI use

Adapted code: [fill in: "none", or the source of each adapted piece of code].
Our use of AI tools is described in Appendix B of the report.
