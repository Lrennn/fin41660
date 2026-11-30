"""
plots.py - figures used by the app and saved for the report.

Owner: Role C.  Task Guide: E7.
Each function returns a Plotly figure (import plotly.graph_objects as go). The app shows it with
st.plotly_chart(fig); the camera icon on every chart saves a PNG for the report.
Use one fixed colour per model in every chart (e.g. OLS always blue).
"""

from core import config  # noqa: F401  (used once the functions are written)


def plot_forecasts(forecasts, h, race):
    """Forecasts of every model in `race` against the realised values over the evaluation window.  TODO (task E7)."""
    raise NotImplementedError(f"Role C, task E7, core/plots.py: plot_forecasts(race='{race}')")


def plot_cum_loss_diff(forecasts, h, race):
    """Cumulative sum over time of (benchmark loss - model loss), one line per model.

    A rising line means the model is winning. Squared error for the mean race, QLIKE for the
    volatility race.  TODO (task E7).
    """
    raise NotImplementedError(f"Role C, task E7, core/plots.py: plot_cum_loss_diff(race='{race}')")
