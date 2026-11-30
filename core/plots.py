# --- DELETE BEFORE SUBMISSION ------------------------------------------------
# Plotly figures for the app and the report. Each function returns a figure;
# app.py shows it with st.plotly_chart. Use one fixed colour per model everywhere.
# -----------------------------------------------------------------------------


def plot_forecasts(forecasts, h, race):
    """Forecasts of every model in `race` against realised values over the evaluation window."""
    raise NotImplementedError


def plot_cum_loss_diff(forecasts, h, race):
    """Cumulative benchmark loss minus model loss over time; a rising line means the model is winning."""
    raise NotImplementedError
