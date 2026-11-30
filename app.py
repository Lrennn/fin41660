"""
app.py - the Streamlit dashboard.

Owner: Role D.  Task Guide: P1-P5.
Run it:  Terminal -> New Terminal, then type   streamlit run app.py
Stop it: click in the terminal and press Ctrl+C.

Until outputs/forecasts.csv exists, the app shows the MOCK table from tests/ so it can be built early.
Parts whose functions are not written yet show a grey note naming the owner and task.
"""

import pandas as pd
import streamlit as st

from core import config, evaluation, plots
from core.forecast import load_forecasts

st.set_page_config(page_title="USD/JPY Forecasting Horserace", layout="wide")
st.title("USD/JPY Forecasting Horserace")
st.caption("OLS, ARIMA and GARCH against naive benchmarks, with genuine out-of-sample forecasts.")


# ------------------------------------------------------------------ load forecasts
@st.cache_data
def cached_forecasts(path, modified):  # `modified` makes the cache reload when the file changes
    return load_forecasts(path)


if config.FORECASTS.exists():
    path, is_mock = config.FORECASTS, False
elif config.MOCK_FORECASTS.exists():
    path, is_mock = config.MOCK_FORECASTS, True
else:
    st.error("No forecast table found. Run reproduce.py, or make the mock table with tests/make_mock_forecasts.py.")
    st.stop()

try:
    fc = cached_forecasts(str(path), path.stat().st_mtime)
except ValueError as e:
    st.error(f"The forecast table has the wrong format: {e}")
    st.stop()

if is_mock:
    st.warning("Showing MOCK data from tests/mock_forecasts.csv. Real results appear once outputs/forecasts.csv exists.")

# ------------------------------------------------------------------ sidebar controls (task P2)
st.sidebar.header("Controls")
h = st.sidebar.radio("Forecast horizon (days)", config.HORIZONS)
sel = fc[fc["h"] == h]
origins = sorted(sel["origin"].unique())
if not origins:
    st.error(f"No forecasts for h = {h} in the table.")
    st.stop()

n_max = len(origins)
n_min = min(250, n_max)
if n_max > n_min:
    n_eval = st.sidebar.slider("Evaluation window (most recent days)", min_value=n_min, max_value=n_max, value=n_max)
else:
    n_eval = n_max
    st.sidebar.caption(f"Evaluation window: {n_max} days (too few to shorten).")
sel = sel[sel["origin"].isin(origins[-n_eval:])]
st.sidebar.caption(f"Evaluation window: {pd.Timestamp(origins[-n_eval]).date()} to {pd.Timestamp(origins[-1]).date()}")


# ------------------------------------------------------------------ helpers
def show_or_explain(make, *args, chart=False):
    """Show a table or chart, or a grey note if its function is not written yet."""
    try:
        result = make(*args)
    except NotImplementedError as e:
        st.info(f"Not available yet - {e}")
        return
    if chart:
        st.plotly_chart(result)
    else:
        st.dataframe(result, hide_index=True)


def race_tab(race):
    models = config.MEAN_MODELS if race == "mean" else config.VOL_MODELS
    rows = sel[sel["model"].isin(models)]
    st.subheader("Scoreboard")
    show_or_explain(evaluation.scoreboard, rows, h, race)
    st.subheader("Who is winning as time goes by")
    show_or_explain(plots.plot_cum_loss_diff, rows, h, race, chart=True)
    st.subheader("Forecasts against realised values")
    show_or_explain(plots.plot_forecasts, rows, h, race, chart=True)
    with st.expander("Forecast rows used in this tab"):
        st.dataframe(rows, hide_index=True)


# ------------------------------------------------------------------ tabs
tab_data, tab_models, tab_mean, tab_vol = st.tabs(["Data", "Models", "Mean race", "Volatility race"])

with tab_data:
    if config.SNAPSHOT.exists():
        data = pd.read_csv(config.SNAPSHOT, index_col=0, parse_dates=True)
        st.subheader("USD/JPY (yen per dollar)")
        st.line_chart(data["DEXJPUS"])
        if "r" in data.columns:
            st.subheader("Daily returns (%)")
            st.line_chart(data["r"])
    else:
        st.info("Not available yet - Role A, tasks D1-D4: data/usdjpy_snapshot.csv")

with tab_models:
    tables = sorted(p for p in config.OUTPUTS.glob("*.csv") if p.name != "forecasts.csv")
    if tables:
        for p in tables:
            st.subheader(p.stem.replace("_", " ").capitalize())
            st.dataframe(pd.read_csv(p), hide_index=True)
    else:
        st.info("Not available yet - Roles A and B save estimation-window tables (Table 1, OLS output, BIC grids) as CSV files in outputs/.")

with tab_mean:
    race_tab("mean")

with tab_vol:
    race_tab("vol")
