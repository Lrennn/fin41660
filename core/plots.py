"""Plotly figures for the app and the report.

Each function returns a plotly Figure; app.py shows it with st.plotly_chart and
reproduce.py saves it for the report. Every model has one fixed colour in every chart.
"""

import plotly.graph_objects as go

from core import config
from core.evaluation import cumulative_loss_diff, wide_table

# One fixed colour per model (Okabe-Ito palette, readable for colour-blind viewers).
COLORS = {
    "zero": "#000000",
    "hist_mean": "#999999",
    "ols": "#0072B2",
    "arima": "#D55E00",
    "roll_var": "#000000",
    "ewma": "#999999",
    "garch": "#009E73",
}
ACTUAL_COLOR = "rgba(120, 120, 120, 0.45)"
RACE_MODELS = {"mean": config.MEAN_MODELS, "vol": config.VOL_MODELS}


def _label(model):
    return config.MODEL_LABELS.get(model, model)


def _layout(fig, title, y_title):
    # Legend below the plot: when it wraps onto more lines it grows downwards, not into the title.
    fig.update_layout(title=title, yaxis_title=y_title, xaxis_title="Forecast origin",
                      hovermode="x unified", height=480, template="plotly_white",
                      legend=dict(orientation="h", yanchor="top", y=-0.2, x=0),
                      margin=dict(l=10, r=10, t=70, b=10))
    return fig


def plot_forecasts(forecasts, h, race):
    """Forecasts of every model in `race` against realised values over the evaluation window."""
    wide = wide_table(forecasts, h, RACE_MODELS[race])
    fig = go.Figure()
    if race == "mean":
        actual_name = "Realised return" if h == 1 else f"Realised {h}-day return"
    else:
        actual_name = ("Realised squared return (proxy)" if h == 1
                       else f"Realised sum of {h} squared returns (proxy)")
    fig.add_trace(go.Scatter(x=wide.index, y=wide["actual"], name=actual_name, mode="lines",
                             line=dict(color=ACTUAL_COLOR, width=1)))
    for m in RACE_MODELS[race]:
        if m in wide.columns:
            fig.add_trace(go.Scatter(x=wide.index, y=wide[m], name=_label(m), mode="lines",
                                     line=dict(color=COLORS.get(m), width=1.6)))
    if race == "mean":
        target = "return" if h == 1 else f"{h}-day return"
        title, unit = f"Return forecasts vs realised {target} (h = {h})", "%"
    else:
        proxy = "squared return" if h == 1 else f"sum of {h} squared returns"
        title, unit = f"Variance forecasts vs realised {proxy} (h = {h})", "%²"
        # Squared returns have a few huge spikes; cap the axis so the forecasts stay visible,
        # and say how many realised values lie above the visible range.
        cap = float(wide["actual"].quantile(0.99))
        top = 1.05 * max(cap, float(wide[[m for m in RACE_MODELS[race] if m in wide.columns]].max().max()))
        fig.update_yaxes(range=[0, top])
        n_off = int((wide["actual"] > top).sum())
        if n_off:
            fig.add_annotation(text=f"Axis capped: {n_off} realised values above {top:.1f} not shown in full",
                               xref="paper", yref="paper", x=0.99, y=0.98, xanchor="right", yanchor="top",
                               showarrow=False, font=dict(size=11, color="#6B7280"),
                               bgcolor="rgba(255,255,255,0.85)")
    return _layout(fig, title, unit)


def plot_cum_loss_diff(forecasts, h, race):
    """Cumulative benchmark loss minus model loss over time; a rising line means the model is winning."""
    cum = cumulative_loss_diff(forecasts, h, race)
    bench = _label(config.BENCHMARK[race])
    loss = "squared error" if race == "mean" else "QLIKE"
    fig = go.Figure()
    for m in cum.columns:
        fig.add_trace(go.Scatter(x=cum.index, y=cum[m], name=_label(m), mode="lines",
                                 line=dict(color=COLORS.get(m), width=1.8)))
    fig.add_hline(y=0, line=dict(color="black", width=1, dash="dot"))
    title = (f"Cumulative {loss} differential (h = {h})"
             f"<br><sup>{bench} minus each model: above zero and rising = the model is winning</sup>")
    return _layout(fig, title, f"Cumulative {loss} differential")


def save_figure(fig, path_stem):
    """Save a figure as PNG for the report (needs the `kaleido` package), else as HTML.

    Returns the path written.
    """
    try:
        path = path_stem.with_suffix(".png")
        fig.write_image(path, width=1100, height=500, scale=2)
    except Exception:
        path = path_stem.with_suffix(".html")
        fig.write_html(path, include_plotlyjs="cdn")
    return path
