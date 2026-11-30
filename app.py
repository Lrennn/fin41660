"""Streamlit dashboard for the USD/JPY forecasting horserace.

Run:  streamlit run app.py
"""

import pandas as pd
import streamlit as st

from core import config, evaluation, plots
from core.forecast import load_forecasts

st.set_page_config(page_title="USD/JPY Forecasting Horserace", layout="wide")
st.title("USD/JPY Forecasting Horserace")
st.caption("OLS, ARIMA and GARCH against naive benchmarks, with genuine out-of-sample forecasts.")


@st.cache_data
def cached_forecasts(path, modified):
    """Load the forecast table; `modified` refreshes the cache when the file changes."""
    return load_forecasts(path)


@st.cache_data
def cached_data(path, modified):
    return pd.read_csv(path, index_col=0, parse_dates=True)


path = config.FORECASTS
# --- DELETE BEFORE SUBMISSION ------------------------------------------------
if not path.exists() and config.MOCK_FORECASTS.exists():
    path = config.MOCK_FORECASTS
    st.warning("Showing example data until outputs/forecasts.csv exists.")
# -----------------------------------------------------------------------------
if not path.exists():
    st.error("No forecast table found. Run `python reproduce.py` first.")
    st.stop()

try:
    fc = cached_forecasts(str(path), path.stat().st_mtime)
except ValueError as e:
    st.error(f"The forecast table has the wrong format: {e}")
    st.stop()

# Sidebar controls
st.sidebar.header("Controls")
h = st.sidebar.radio("Forecast horizon (days)", config.HORIZONS)
sel = fc[fc["h"] == h]
origins = sorted(sel["origin"].unique())
if not origins:
    st.error(f"No forecasts for h = {h}.")
    st.stop()

n_max = len(origins)
n_min = min(250, n_max)
if n_max > n_min:
    n_eval = st.sidebar.slider("Evaluation window (most recent days)", min_value=n_min, max_value=n_max, value=n_max)
else:
    n_eval = n_max
sel = sel[sel["origin"].isin(origins[-n_eval:])]
st.sidebar.caption(f"{n_eval} forecasts, {pd.Timestamp(origins[-n_eval]).date()} to {pd.Timestamp(origins[-1]).date()}")


def show(make, *args, chart=False):
    """Display a table or chart; show a short note if the function is not available yet."""
    try:
        result = make(*args)
    except NotImplementedError:
        st.info(f"Not available yet: `{make.__module__}.{make.__name__}()`.")
        return
    if chart:
        st.plotly_chart(result)
    else:
        st.dataframe(result, hide_index=True)


def race_tab(race):
    models = config.MEAN_MODELS if race == "mean" else config.VOL_MODELS
    rows = sel[sel["model"].isin(models)]
    st.subheader("Scoreboard")
    show(evaluation.scoreboard, rows, h, race)
    st.subheader("Cumulative loss differential")
    show(plots.plot_cum_loss_diff, rows, h, race, chart=True)
    st.subheader("Forecasts against realised values")
    show(plots.plot_forecasts, rows, h, race, chart=True)
    with st.expander("Forecast data"):
        st.dataframe(rows, hide_index=True)


tab_data, tab_models, tab_mean, tab_vol = st.tabs(["Data", "Models", "Mean race", "Volatility race"])

with tab_data:
    if config.SNAPSHOT.exists():
        data = cached_data(str(config.SNAPSHOT), config.SNAPSHOT.stat().st_mtime)
        st.subheader("USD/JPY (yen per dollar)")
        st.line_chart(data["DEXJPUS"])
        st.subheader("Daily returns (%)")
        st.line_chart(data["r"])
    else:
        st.info("Data snapshot not found. Run `python -m core.data`.")

with tab_models:
    tables = sorted(p for p in config.OUTPUTS.glob("*.csv")
                    if p.name != config.FORECASTS.name and not p.name.startswith("scoreboard"))
    if tables:
        for p in tables:
            st.subheader(p.stem.replace("_", " ").capitalize())
            st.dataframe(pd.read_csv(p), hide_index=True)
    else:
        st.info("No estimation-window tables in outputs/ yet.")

with tab_mean:
    race_tab("mean")

with tab_vol:
    race_tab("vol")
