"""Streamlit dashboard for the USD/JPY forecasting horserace.

Run:  streamlit run app.py

The app reads the forecasts written by reproduce.py and recomputes every scoreboard
and test with core.evaluation, so its numbers match reproduce.py by construction.
"""

import html
import math
import re
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import config, evaluation, plots
from core import models_mean as mm
from core import models_vol as mv
from core.forecast import load_forecasts

INK = "#1D1D1F"                           # text colour of the theme (.streamlit/config.toml)
ACCENT = "#0066CC"                        # blue accent of the theme
WINDOW_SHADE = "rgba(0, 102, 204, 0.08)"  # light blue band for the evaluation window
LOSES_SHADE = "background-color: #F2F2F4; color: #636366"   # losing score: greyed out, 5.4:1
# Modern macOS look: light grey page, white rounded cards, a segmented control for the tabs and
# one blue accent. Only the appearance changes; every control is Streamlit's own. Headings use
# the system font on Apple devices (SF Pro) and Inter elsewhere.
SYSTEM_FONT = '-apple-system, BlinkMacSystemFont, "SF Pro Display", "Inter", "Segoe UI", sans-serif'
CARD_CSS = """
<style>
/* Light grey page behind the cards (the theme background stays white, so tables and fields
   inside the cards are white) */
[data-testid="stAppViewContainer"], [data-testid="stHeader"] { background: #F5F5F7; }
h1, h2, h3, h4, h5, h6 { font-family: SYSTEM_FONT !important; letter-spacing: -0.015em;
                         font-variant-numeric: lining-nums; }
/* Cards: white, rounded, a hairline edge and a soft shadow */
[class*="st-key-card_"] {
    background: #FFFFFF;
    border: 1px solid rgba(0, 0, 0, 0.06) !important;
    border-radius: 14px !important;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04), 0 6px 20px rgba(0, 0, 0, 0.05);
    padding: 18px 20px !important;
}
.card-title { font-family: SYSTEM_FONT; font-weight: 600; font-size: 1.0625rem; line-height: 1.3;
              letter-spacing: -0.01em; color: #1D1D1F; }
.hero-question { font-family: SYSTEM_FONT; font-weight: 700; font-size: 2rem; line-height: 1.15;
                 letter-spacing: -0.025em; color: #1D1D1F; margin: 2px 0 10px; }
.hero-text { font-size: 1.05rem; color: #636366; max-width: 48rem; }
/* KPI cards: small grey label above a large number */
[class*="st-key-card_kpi"] [data-testid="stMetricLabel"] p {
    font-size: 0.8rem; font-weight: 500; color: #636366;
}
/* Tabs as a segmented control: grey track, the selected segment raised in white */
[role="tablist"] { background: #E8E8ED; border-radius: 10px; padding: 3px; gap: 2px;
                   width: fit-content; max-width: 100%; overflow-x: auto; }
[role="tablist"]::after, [data-testid="stTab"] .react-aria-SelectionIndicator { display: none; }
[data-testid="stTab"] { height: 32px; padding: 0 14px !important; border-radius: 8px;
                        background: transparent; transition: background 0.15s; }
[data-testid="stTab"] p { color: #1D1D1F !important; font-weight: 500; }
[data-testid="stTab"]:hover { background: rgba(0, 0, 0, 0.05); }
[data-testid="stTab"][aria-selected="true"] {
    background: #FFFFFF; box-shadow: 0 1px 3px rgba(0, 0, 0, 0.12), 0 0 0 0.5px rgba(0, 0, 0, 0.04);
}
[data-testid="stTab"][aria-selected="true"] p { font-weight: 600; }
[data-testid="stTab"]:focus-visible { outline: 2px solid #0066CC; outline-offset: 2px; }
@media (prefers-reduced-motion: reduce) { [data-testid="stTab"] { transition: none; } }
/* Disclosure areas and the sidebar edge */
[data-testid="stExpander"] details { background: #FFFFFF; border: 1px solid rgba(0, 0, 0, 0.08);
                                     border-radius: 12px; }
[data-testid="stSidebar"] { border-right: 1px solid rgba(0, 0, 0, 0.08); }
/* Secondary text: Streamlit fades captions to 60% opacity, which falls below 4.5:1; a solid
   grey instead gives 5.9:1 on the cards and 5.0:1 or better on the grey surfaces */
[data-testid="stCaptionContainer"] { opacity: 1 !important; color: #636366 !important; }
[data-testid="stCaptionContainer"] p { color: #636366 !important; }
/* metrics: long values, labels and deltas wrap instead of being cut off with "…" on narrow screens */
[data-testid="stMetricValue"] *, [data-testid="stMetricLabel"] *, [data-testid="stMetricDelta"] * {
    white-space: normal !important; overflow: visible !important; text-overflow: clip !important;
}
[data-testid="stMetricValue"] { line-height: 1.2; font-weight: 600; letter-spacing: -0.02em; }
[class*="st-key-card_winner"] [data-testid="stMetricValue"] { font-size: 2.1rem; }
/* KPI cards line up row by row: the number stays on one line (its font shrinks with the
   window); on narrower windows every label gets room for two lines, wrapped or not */
[class*="st-key-card_kpi"] [data-testid="stMetricValue"] { font-size: clamp(1.3rem, 2.2vw, 1.9rem); }
[class*="st-key-card_kpi"] [data-testid="stMetricValue"] * { white-space: nowrap !important; }
@media (max-width: 1300px) {
    [class*="st-key-card_kpi"] [data-testid="stMetricLabel"] { min-height: 2.6em; align-items: flex-start; }
    [class*="st-key-card_kpi"] [data-testid="stMetricLabel"] p {
        word-break: normal !important; overflow-wrap: normal !important;
    }
}
</style>
""".replace("SYSTEM_FONT", SYSTEM_FONT)
READ_ME = (
    '<div class="hero-question">Can any model beat a naive forecast?</div>'
    '<div class="hero-text">OLS and ARIMA race a random walk for the return; GARCH races a rolling variance '
    "for its volatility. Every forecast is made out of sample, with a rolling window re-estimated along "
    "the way.</div>"
)
ALPHA = evaluation.ALPHA   # significance level, set once in core/evaluation.py
RACE_TITLE = {"mean": "Mean race", "vol": "Volatility race"}
# How each race scores a model against its benchmark, using the loss of the DM test
# (core/evaluation.py): the RMSE ratio in the mean race (squared-error DM test) and the
# QLIKE difference in the volatility race. QLIKE can be negative, so evaluation.py
# reports a difference (model minus benchmark), not a ratio.
SCORE = {
    "mean": dict(loss="RMSE", col="RMSE ratio", kind="ratio"),
    "vol": dict(loss="QLIKE", col="QLIKE diff", kind="diff"),
}

# Models shown by default in the forecast chart: the benchmark and the main challengers.
DEFAULT_SHOWN = {"mean": ["zero", "ols", "arima"], "vol": ["roll_var", "garch"]}

# Estimation-window tables for the Models tab: file stem -> (column, title, caption).
MODEL_TABLES = {
    "ols_coefficients": ("mean", "OLS with lagged regressors (h = 1)", "HAC standard errors."),
    "arima_selection": ("mean", "ARIMA order selection by AIC",
                        "Ranked by AIC (lower is better). The selected order has the lowest AIC among the "
                        "fits whose estimation converged; BIC is shown for comparison."),
    "arima_coefficients": ("mean", "ARIMA estimates", None),
    "diagnostic_tests": ("mean", "Residual diagnostics: returns, OLS and ARIMA",
                         "Returns row: Ljung-Box on squared returns. Small p-values = structure left over."),
    "garch_selection": ("vol", "GARCH specification by BIC", "Lower BIC is better."),
    "garch_coefficients": ("vol", "GARCH estimates", None),
    "garch_diagnostics": ("vol", "GARCH diagnostics on standardised residuals", None),
}

# "Beat the model" game
GAME_ROUNDS = 10
HISTORY_DAYS = 60
LEADERBOARD = config.ROOT / "leaderboard.csv"   # local file, not part of the results (.gitignore)
YOU = "You"

st.set_page_config(page_title="USD/JPY Forecasting Horserace", layout="wide")
st.markdown(CARD_CSS, unsafe_allow_html=True)
st.title("USD/JPY Forecasting Horserace")


@st.cache_data
def cached_forecasts(path, modified):
    """Load the forecast table; `modified` refreshes the cache when the file changes."""
    return load_forecasts(path)


@st.cache_data
def cached_csv(path, modified, **kwargs):
    return pd.read_csv(path, **kwargs)


def read_csv(path, **kwargs):
    return cached_csv(str(path), path.stat().st_mtime, **kwargs)


def snapshot_date():
    """Retrieval date recorded in data/SOURCE.txt, or None."""
    m = re.search(r"Snapshot date:\s*(\S+)", config.SOURCE_NOTE.read_text(encoding="utf-8"))
    return m.group(1) if m else None


def label(model):
    """Display name of a model, or of a pair such as 'ols vs arima'."""
    model = str(model)
    if " vs " in model:
        return " vs ".join(label(part.strip()) for part in model.split(" vs ", 1))
    return config.MODEL_LABELS.get(model, model)


def fmt_date(ts):
    return pd.Timestamp(ts).strftime("%Y-%m-%d")


# ---------------------------------------------------------------------------
# Data, forecasts and sidebar controls
# ---------------------------------------------------------------------------
if not (config.SNAPSHOT.exists() and config.FORECASTS.exists()):
    st.error("Data snapshot or forecast table not found. Run `python reproduce.py` first.")
    st.stop()
data = read_csv(config.SNAPSHOT, index_col=0, parse_dates=True)
fc = cached_forecasts(str(config.FORECASTS), config.FORECASTS.stat().st_mtime)

st.sidebar.header("Controls")
h = st.sidebar.radio("Forecast horizon", config.HORIZONS,
                     format_func=lambda k: f"{k} day" if k == 1 else f"{k} days")
sel = fc[fc["h"] == h]
origins = sorted(sel["origin"].unique())
n_eval = st.sidebar.slider("Evaluation window (most recent forecasts)",   # the brief requires at least
                           min_value=250, max_value=len(origins), value=len(origins))   # 250 forecasts
sel = sel[sel["origin"].isin(origins[-n_eval:])]
window = (sel["target"].min(), sel["target"].max())
st.sidebar.caption("Keeps the most recent forecasts of the same rolling exercise; the models are not "
                   "re-selected. The full window gives the numbers of `reproduce.py` and the report.")


# ---------------------------------------------------------------------------
# Scoreboards (computed once per run, shared by the Overview and race tabs)
# ---------------------------------------------------------------------------
def race_rows(race):
    models = config.MEAN_MODELS if race == "mean" else config.VOL_MODELS
    return sel[sel["model"].isin(models)]


races = {race: (race_rows(race), evaluation.scoreboard(race_rows(race), h, race)) for race in ("mean", "vol")}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def card(name, stretch=False):
    """A white card (bordered container); the key gives it the CSS class st-key-card_<name>.

    stretch=True fills the height of its column, so cards side by side line up.
    """
    return st.container(border=True, key=f"card_{name}", height="stretch" if stretch else "content")


def card_title(text):
    """Title at the top of a card."""
    st.markdown(f'<div class="card-title" role="heading" aria-level="3">{html.escape(text)}</div>',
                unsafe_allow_html=True)


def show_chart(fig, key):
    """Plotly chart on a transparent background, so it sits cleanly on the white card."""
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font_family="Inter, sans-serif", font_color=INK,
                      xaxis_title_font_color=INK, yaxis_title_font_color=INK,
                      title_font_family="Inter, sans-serif", title_font_color=INK)
    st.plotly_chart(fig, key=key)


def line_chart(series, title, y_title):
    """Single-series time-series chart with the selected evaluation window shaded."""
    fig = go.Figure(go.Scatter(
        x=series.index, y=series.values, mode="lines",
        line=dict(color=INK, width=1.1),
        hovertemplate="%{x|%d %b %Y}<br>%{y:.3f}<extra></extra>",
    ))
    fig.add_vrect(x0=window[0], x1=window[1], fillcolor=WINDOW_SHADE, line_width=0, layer="below",
                  annotation_text="Evaluation window", annotation_position="top left")
    fig.update_layout(title=title, yaxis_title=y_title, height=320, showlegend=False,
                      hovermode="x", margin=dict(l=10, r=10, t=50 if title else 30, b=10))
    return fig


def p_text(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def significance(p):
    return f"the difference is {'' if p < ALPHA else 'not '}significant at the 5% level (DM {p_text(p)})"


def beats(score, kind):
    """True if a model with this score beats the benchmark."""
    return score < 1 if kind == "ratio" else score < 0


def score_text(score, race, bench):
    """E.g. 'RMSE 0.17% higher than Random walk' or 'QLIKE 0.0390 lower than Rolling variance'."""
    s = SCORE[race]
    if s["kind"] == "ratio":
        pct = abs(1 - score) * 100
        size = "less than 0.01%" if pct < 0.01 else f"{pct:.2f}%" if pct < 1 else f"{pct:.1f}%"
    else:
        size = f"{abs(score):.4f}"
    if score == (1 if s["kind"] == "ratio" else 0):
        return f"same {s['loss']} as {bench}"
    return f"{s['loss']} {size} {'lower' if beats(score, s['kind']) else 'higher'} than {bench}"


def verdicts(board, race):
    """One plain-English sentence per model, from its score against the benchmark and the tests."""
    s = SCORE[race]
    bench = label(config.BENCHMARK[race])
    loss_of = {label(m): loss for m, loss in zip(board["model"], board[s["loss"]])}

    out = []
    for _, row in board.iterrows():
        name, score, p = label(row["model"]), row[s["col"]], row["p-value"]
        if name == bench:
            continue
        if " vs " in name:  # DM test between the two mean models
            a, b = name.split(" vs ")
            la, lb = loss_of[a], loss_of[b]
            win = a if la < lb else b
            out.append(f"**{name}**: {win} has the lower {s['loss']} "
                       f"({min(la, lb):.4f} vs {max(la, lb):.4f}); {significance(p)}.")
            continue
        loses = "" if beats(score, s["kind"]) else f", so {name} loses to the benchmark on {s['loss']}"
        sentence = f"**{name}**: {score_text(score, race, bench)}{loses}; {significance(p)}"
        if "CW p-value" in board.columns:   # Clark–West test of the nested mean models
            cw = row["CW p-value"]
            sentence += f"; Clark–West one-sided {p_text(cw)}"
            if (cw < ALPHA) != (p < ALPHA):
                sentence += (", which does" if cw < ALPHA else ", which does not") + \
                            " reject equal accuracy once nesting is taken into account"
        out.append(sentence + ".")
    return out


def styled(board):
    """Scoreboard with model labels, losing scores shaded red and significant p-values in bold."""
    board = board.assign(model=board["model"].map(label))
    ratio_cols = [c for c in board.columns if c.endswith("ratio")]
    diff_cols = [c for c in board.columns if c.endswith("diff")]
    p_cols = [c for c in board.columns if c.endswith("p-value")]
    return (board.style.format(precision=4)
            .map(lambda v: LOSES_SHADE if v > 1 else "", subset=ratio_cols)       # NaN compares False
            .map(lambda v: LOSES_SHADE if v > 0 else "", subset=diff_cols)
            .map(lambda v: "font-weight: bold" if v < ALPHA else "", subset=p_cols))


SCOREBOARD_NOTE = {
    "mean": ("Ratios are model loss / benchmark loss; greyed out = above one, the model loses to the benchmark. "
             "DM: squared-error loss, two-sided; a negative statistic favours the model. "
             "CW: Clark–West test for nested models, one-sided; a positive statistic favours the model. "
             "Bold p-value = significant at 5%."),
    "vol": ("Var RMSE ratio = model / benchmark; QLIKE diff = model − benchmark, because QLIKE can be "
            "negative. Greyed out = the model loses to the benchmark. DM: QLIKE loss, two-sided; a negative "
            "statistic favours the model. Bold p-value = significant at 5%."),
}
FURTHER_NOTE = {
    "mean": ("Mincer–Zarnowitz: actual = a + b·forecast with HAC errors; the Wald test of a = 0, b = 1 checks "
             "unbiasedness (not defined for the constant zero forecast). Hit rate and the "
             "Pesaran–Timmermann test check whether the forecasts get the direction of the return right."),
    "vol": ("Mincer–Zarnowitz: realised variance = a + b·forecast with HAC errors; the Wald test of a = 0, "
            "b = 1 checks whether the variance forecasts are unbiased."),
}


# ---------------------------------------------------------------------------
# Overview: the winner of each race
# ---------------------------------------------------------------------------
def winner_card(race):
    board = races[race][1]
    s = SCORE[race]
    bench = label(config.BENCHMARK[race])
    # the models against the benchmark (the row "ols vs arima" compares two models instead)
    rivals = board[(board["model"] != config.BENCHMARK[race]) & ~board["model"].str.contains(" vs ")]
    best = rivals.loc[rivals[s["col"]].idxmin()]
    name, score, p = label(best["model"]), best[s["col"]], best["p-value"]
    gap = f"{(score - 1) * 100:+.2f}%" if s["kind"] == "ratio" else f"{score:+.4f}"
    with card(f"winner_{race}", stretch=True):
        card_title(RACE_TITLE[race])
        if beats(score, s["kind"]):
            sig = significance(p)
            st.metric(f"Winner by {s['loss']}", name, delta=f"{gap} {s['loss']} vs {bench}",
                      delta_color="inverse")
            st.markdown(f"{score_text(score, race, bench)}. {sig[0].upper() + sig[1:]}.")
        else:
            st.metric(f"Winner by {s['loss']}", bench, delta=f"Best challenger {name}: {gap} {s['loss']}",
                      delta_color="off", delta_arrow="off")
            st.markdown(f"No model beats the benchmark on {s['loss']}. {name}: "
                        f"{score_text(score, race, bench)}; {significance(p)}.")


def significant_wins():
    """(number of models that beat their benchmark at the 5% level, number of models compared)."""
    wins = total = 0
    for race, (_, board) in races.items():
        s = SCORE[race]
        rivals = board[(board["model"] != config.BENCHMARK[race]) & ~board["model"].str.contains(" vs ")]
        total += len(rivals)
        wins += sum(beats(sc, s["kind"]) and p < ALPHA for sc, p in zip(rivals[s["col"]], rivals["p-value"]))
    return wins, total


def kpi_row():
    """Headline numbers at the top of the Overview (rule: key metrics first)."""
    wins, total = significant_wins()
    cols = st.columns(4)
    month = lambda d: pd.Timestamp(d).strftime("%b %Y")
    items = [   # short labels and numbers, so the four cards line up
        ("Trading days", f"{len(data):,}", f"{month(data.index[0])} – {month(data.index[-1])}"),
        ("Forecasts", f"{n_eval:,}", f"h = {h} · {month(window[0])} – {month(window[1])}"),
        ("Rolling window", f"{config.WINDOW_LENGTH:,}", f"days · refit every {config.REFIT_EVERY}"),
        ("Significant wins", f"{wins} of {total}", "DM test, 5% level"),
    ]
    for i, (col, (name, value, note)) in enumerate(zip(cols, items)):
        with col, card(f"kpi_{i}", stretch=True):
            st.metric(name, value)
            st.caption(note)


# ---------------------------------------------------------------------------
# Race tabs
# ---------------------------------------------------------------------------
def show_forecast_chart(fig, rows, race):
    """C's forecast chart with a model filter and a period switch, so it is not overloaded.

    Hidden models stay in the legend (one click shows them again); nothing is recomputed.
    """
    models = config.MEAN_MODELS if race == "mean" else config.VOL_MODELS
    names = [label(m) for m in models]
    col_models, col_period = st.columns([3, 1])
    shown = col_models.multiselect("Models shown", names, key=f"show_{race}",
                                   default=[label(m) for m in DEFAULT_SHOWN[race]])
    period = col_period.segmented_control("Period", ["Last year", "Full window"], default="Last year",
                                          key=f"period_{race}")
    fig.for_each_trace(lambda t: t.update(visible=True if t.name not in names or t.name in shown
                                          else "legendonly"))
    if period == "Last year":
        end = rows["origin"].max()
        fig.update_xaxes(range=[end - pd.Timedelta(days=365), end])
    show_chart(fig, key=f"fc_{race}")


def race_tab(race):
    rows, board = races[race]
    with card(f"score_{race}"):
        card_title("Scoreboard")
        st.dataframe(styled(board), hide_index=True, placeholder="–")
        st.caption(f"Benchmark: {label(config.BENCHMARK[race])}. {SCOREBOARD_NOTE[race]}")
        for sentence in verdicts(board, race):
            st.markdown(f"- {sentence}")

    with card(f"cumloss_{race}"):
        card_title("Cumulative loss differential")
        show_chart(plots.plot_cum_loss_diff(rows, h, race), key=f"cum_{race}")

    with card(f"forecasts_{race}"):
        card_title("Forecasts against realised values")
        show_forecast_chart(plots.plot_forecasts(rows, h, race), rows, race)

    with card(f"tests_{race}"):
        card_title("Further tests")
        st.dataframe(styled(evaluation.further_tests(rows, h, race)), hide_index=True, placeholder="–")
        st.caption(FURTHER_NOTE[race])
    with st.expander("Forecast data"):
        st.dataframe(rows.assign(model=rows["model"].map(label)), hide_index=True, placeholder="–")


# ---------------------------------------------------------------------------
# Models tab: estimation-window tables written by core/models_mean.py and core/models_vol.py
# ---------------------------------------------------------------------------
def models_tab():
    n_est = config.n_estimation(len(data))
    st.caption(f"All tables are estimated on the estimation window only ({fmt_date(data.index[0])} to "
               f"{fmt_date(data.index[n_est - 1])}, {n_est:,} days). "
               "The selected specifications are then kept fixed in the rolling forecasts.")
    order = f"ARIMA{tuple(mm.ARIMA_ORDER)}"
    col = dict(zip(("mean", "vol"), st.columns(2)))
    with col["mean"]:
        st.markdown(f"#### Mean models  \nForecasts use OLS on lagged Δ2-year yield and ΔVIX, and **{order}**.")
    with col["vol"]:
        st.markdown(f"#### Variance models  \nForecasts use **{mv.GARCH_NAME}** with zero mean.")

    for stem, (side, title, note) in MODEL_TABLES.items():
        with col[side], card(f"table_{stem}"):
            card_title(title)
            st.dataframe(read_csv(config.OUTPUTS / f"{stem}.csv").style.format(precision=4),
                         hide_index=True, placeholder="–")
            if note:
                st.caption(note)


# ---------------------------------------------------------------------------
# "Beat the model" game: forecast the next day's return against the mean models
# ---------------------------------------------------------------------------
def game_table():
    """h = 1 mean-race forecasts, one row per origin, with the target date and the actual return."""
    one = fc[(fc["h"] == 1) & fc["model"].isin(config.MEAN_MODELS)]
    wide = one.pivot_table(index="origin", columns="model", values="forecast")
    return wide.join(one.groupby("origin")[["target", "actual"]].first())


def start_game(pool):
    rng = np.random.default_rng()
    st.session_state.game_rounds = sorted(rng.choice(pool, size=min(GAME_ROUNDS, len(pool)), replace=False))
    st.session_state.game_i = 0
    st.session_state.game_log = []
    st.session_state.game_revealed = False
    st.session_state.game_saved = False


def submit_guess(record, key):
    st.session_state.game_log.append({**record, YOU: st.session_state[key]})
    st.session_state.game_revealed = True


def next_round():
    st.session_state.game_i += 1
    st.session_state.game_revealed = False


def game_scores(log):
    """RMSE of every player over the rounds played, and its ratio to the random walk."""
    df = pd.DataFrame(log)
    players = [YOU] + [label(m) for m in config.MEAN_MODELS]
    rmse = {p: math.sqrt(((df[p] - df["actual"]) ** 2).mean()) for p in players}
    rw = rmse[label(config.BENCHMARK["mean"])]
    out = pd.DataFrame({"Player": players, "RMSE": [rmse[p] for p in players],
                        "Ratio to random walk": [rmse[p] / rw for p in players]})
    return out.sort_values("RMSE").reset_index(drop=True)


def read_leaderboard():
    return pd.read_csv(LEADERBOARD) if LEADERBOARD.exists() else pd.DataFrame()


def save_score(scores, rounds):
    name = st.session_state.get("game_name", "")
    s = scores.set_index("Player")
    entry = {"Name": name.strip()[:20] or "Anonymous", "Date": date.today().isoformat(), "Rounds": rounds,
             "Your RMSE": s.loc[YOU, "RMSE"], "Ratio to random walk": s.loc[YOU, "Ratio to random walk"],
             "ARIMA ratio": s.loc[label("arima"), "Ratio to random walk"],
             "OLS ratio": s.loc[label("ols"), "Ratio to random walk"]}
    board = pd.concat([read_leaderboard(), pd.DataFrame([entry])], ignore_index=True)
    try:
        board.to_csv(LEADERBOARD, index=False)
        st.session_state.game_saved = True
    except OSError as e:
        st.warning(f"Could not save the score: {e}")


def history_chart(origin):
    pos = data.index.get_loc(origin)
    hist = data["r"].iloc[max(0, pos - HISTORY_DAYS + 1): pos + 1]
    colors = [INK] * (len(hist) - 1) + [ACCENT]    # today's return in the accent colour
    fig = go.Figure(go.Bar(x=np.arange(-len(hist) + 1, 1), y=hist.values, marker_color=colors,
                           hovertemplate="Day %{x}<br>%{y:.3f}%<extra></extra>"))
    fig.update_layout(height=300, showlegend=False, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis_title="Trading days before the forecast origin (0 = today)",
                      yaxis_title="Daily return (%)")
    return fig, hist


def game_tab():
    st.markdown(f"You see the last {HISTORY_DAYS} daily returns up to a random day of the evaluation window "
                "(the date stays hidden until you answer). Forecast the next day's return and compare your "
                f"running RMSE with the models' genuine out-of-sample forecasts. {GAME_ROUNDS} rounds; h = 1.")
    table = game_table()
    if "game_rounds" not in st.session_state:
        st.button("Start a new game", on_click=start_game, args=(table.index.to_numpy(),), type="primary")
    else:
        rounds, i, log = st.session_state.game_rounds, st.session_state.game_i, st.session_state.game_log
        origin = pd.Timestamp(rounds[i])
        row = table.loc[origin]
        with card("game_round"):
            card_title(f"Round {i + 1} of {len(rounds)}")
            fig, hist = history_chart(origin)
            show_chart(fig, key=f"game_hist_{i}")
            st.caption(f"Last {len(hist)} days: mean {hist.mean():.3f}%, standard deviation {hist.std():.3f}%; "
                       f"today's return {hist.iloc[-1]:.3f}%.")

            if not st.session_state.game_revealed:
                key = f"game_guess_{i}"
                st.number_input("Your forecast of tomorrow's return (%)", min_value=-5.0, max_value=5.0,
                                value=0.0, step=0.05, format="%.2f", key=key)
                record = {"origin": origin, "actual": row["actual"],
                          **{label(m): row[m] for m in config.MEAN_MODELS}}
                st.button("Submit forecast", on_click=submit_guess, args=(record, key), type="primary")
            else:
                last = log[-1]
                st.markdown(f"**{fmt_date(origin)} → {fmt_date(row['target'])}: the actual return was "
                            f"{last['actual']:+.3f}%.**")
                players = [YOU] + [label(m) for m in config.MEAN_MODELS]
                this_round = pd.DataFrame({"Player": players, "Forecast (%)": [last[p] for p in players],
                                           "Squared error": [(last[p] - last["actual"]) ** 2 for p in players]})
                st.dataframe(this_round.sort_values("Squared error").style.format(precision=4), hide_index=True, placeholder="–")
                if i + 1 < len(rounds):
                    st.button("Next round", on_click=next_round, type="primary")

        if log:
            scores = game_scores(log)
            finished = st.session_state.game_revealed and i + 1 == len(rounds)
            with card("game_score"):
                card_title("Final ranking" if finished else f"Running score after {len(log)} rounds")
                st.dataframe(scores.style.format(precision=4), hide_index=True, placeholder="–")
                you = scores.set_index("Player").loc[YOU]
                if finished:
                    beat = you["Ratio to random walk"] < 1
                    st.markdown(f"Your RMSE is {you['RMSE']:.4f}, a ratio of {you['Ratio to random walk']:.3f} to the "
                                f"random walk: you {'beat' if beat else 'did not beat'} the naive forecast.")
                    if not st.session_state.game_saved:
                        st.text_input("Name for the leaderboard", max_chars=20, key="game_name")
                        st.button("Save my score", on_click=save_score, args=(scores, len(log)))
                    else:
                        st.success("Score saved.")
        st.button("Restart", on_click=start_game, args=(table.index.to_numpy(),))

    with card("leaderboard"):
        card_title("Leaderboard")
        lb = read_leaderboard()
        if lb.empty:
            st.caption("No saved scores yet.")
        else:
            st.dataframe(lb.sort_values("Ratio to random walk").head(10).style.format(precision=3, subset=[
                c for c in lb.columns if lb[c].dtype.kind == "f"]), hide_index=True, placeholder="–")


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
(tab_overview, tab_data, tab_models, tab_mean, tab_vol,
 tab_game) = st.tabs(["Overview", "Data", "Models", "Mean race", "Volatility race", "Beat the model"])

with tab_overview:
    with card("readme"):
        st.markdown(READ_ME, unsafe_allow_html=True)
    kpi_row()
    st.subheader(f"Who wins at h = {h}?")
    col_mean, col_vol = st.columns(2)
    with col_mean:
        winner_card("mean")
    with col_vol:
        winner_card("vol")

with tab_data:
    n_est = config.n_estimation(len(data))
    retrieved = snapshot_date()
    st.markdown(
        f"**Sample:** {fmt_date(data.index[0])} to {fmt_date(data.index[-1])}, {len(data):,} trading days "
        f"(FRED: DEXJPUS, DGS2, VIXCLS{f'; retrieved {retrieved}' if retrieved else ''}).  \n"
        f"**Estimation window:** {fmt_date(data.index[0])} to {fmt_date(data.index[n_est - 1])}, "
        f"{n_est:,} days; all model choices use this window only.  \n"
        f"**Evaluation window (selected, shaded):** {fmt_date(window[0])} to {fmt_date(window[1])}, "
        f"{n_eval:,} forecasts at h = {h}."
    )
    with card("level"):
        card_title("USD/JPY (yen per dollar)")
        show_chart(line_chart(data["DEXJPUS"], None, "JPY per USD"), key="level")
    with card("returns"):
        card_title("Daily log returns (%)")
        show_chart(line_chart(data["r"], None, "%"), key="returns")
    with st.expander("Regressors of the OLS model (dated t − 1)"):
        show_chart(line_chart(data["dy2"], "Change in the US 2-year yield (bp)", "bp"), key="dy2")
        show_chart(line_chart(data["dvix"], "Change in the VIX (points)", "points"), key="dvix")

    with card("table1"):
        card_title("Table 1: descriptive statistics of returns (estimation window)")
        st.dataframe(read_csv(config.OUTPUTS / "table1.csv"), hide_index=True, placeholder="–")

with tab_models:
    models_tab()

with tab_mean:
    race_tab("mean")

with tab_vol:
    race_tab("vol")

with tab_game:
    game_tab()
