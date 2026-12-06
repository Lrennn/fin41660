"""Streamlit dashboard for the USD/JPY forecasting horserace.

Run:  streamlit run app.py

The app reads the forecasts written by reproduce.py and recomputes every scoreboard
and test with core.evaluation, so its numbers match reproduce.py by construction.
"""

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

INK = "#222527"                           # text colour of the theme (.streamlit/config.toml)
CORAL = "#E5533F"                         # primary colour of the theme
WINDOW_SHADE = "rgba(255, 205, 64, 0.35)"  # warm yellow band for the evaluation window
# A losing score is greyed out rather than shown in red: red is the theme's accent colour.
LOSES_SHADE = "background-color: rgba(34, 37, 39, 0.07); color: #7A7F84"
CARD_CSS = """
<style>
[class*="st-key-card_"] {
    background: #FFFFFF;
    box-shadow: 0 1px 2px rgba(34, 37, 39, 0.05), 0 6px 18px rgba(34, 37, 39, 0.05);
}
</style>
"""
HERO_HTML = """
<div style="background: linear-gradient(115deg, #FFE171 0%, #FFB27A 55%, #FF7162 100%);
            border-radius: 20px; padding: 26px 30px; color: #222527; margin-bottom: 6px;">
  <div style="font-size: 0.8rem; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase;
              opacity: 0.75;">USD/JPY · daily · 2000–2026 · FRED</div>
  <div style="font-size: 2rem; font-weight: 700; line-height: 1.15; margin: 6px 0 8px;">
    Can any model beat a naive forecast?</div>
  <div style="font-size: 1rem; max-width: 46rem;">
    OLS and ARIMA race a random walk for the return; GARCH races a rolling variance for its volatility.
    Every forecast is made out of sample, with a rolling window re-estimated along the way.</div>
</div>
"""
ALPHA = 0.05
RACE_NAME = {"mean": "mean", "vol": "volatility"}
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
                         "ARCH-LM with 5 lags; Ljung-Box with 5 and 10 lags (on squared returns for the "
                         "returns row, on the residuals otherwise). Small p-values = structure left over."),
    "garch_selection": ("vol", "GARCH specification by BIC", "Lower BIC is better."),
    "garch_coefficients": ("vol", "GARCH estimates", None),
    "garch_diagnostics": ("vol", "GARCH diagnostics on standardised residuals", None),
}
# Files in outputs/ that are not estimation-window tables (shown elsewhere or recomputed live).
NOT_MODEL_TABLES = ("forecasts", "scoreboard", "table1", "further_tests")

# "Beat the model" game
GAME_ROUNDS = 10
HISTORY_DAYS = 60
LEADERBOARD = config.ROOT / "leaderboard.csv"   # local file, not part of the results (.gitignore)
YOU = "You"

st.set_page_config(page_title="USD/JPY Forecasting Horserace", layout="wide")
st.markdown(CARD_CSS, unsafe_allow_html=True)
st.title("USD/JPY Forecasting Horserace")
st.caption("OLS, ARIMA and GARCH against naive benchmarks, with genuine out-of-sample forecasts.")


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
    if not config.SOURCE_NOTE.exists():
        return None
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


def target_text(h):
    """What is forecast at horizon h (core/forecast.py, h_day_targets)."""
    if h == 1:
        return "the next day's return r(t+1); variance target r(t+1)²"
    return (f"the cumulative {h}-day return r(t+1) + … + r(t+{h}); "
            f"variance target r(t+1)² + … + r(t+{h})²")


# ---------------------------------------------------------------------------
# Data, forecasts and sidebar controls
# ---------------------------------------------------------------------------
data = read_csv(config.SNAPSHOT, index_col=0, parse_dates=True) if config.SNAPSHOT.exists() else None

path = config.FORECASTS
if not path.exists():
    st.error("No forecast table found. Run `python reproduce.py` first.")
    st.stop()

try:
    fc = cached_forecasts(str(path), path.stat().st_mtime)
except ValueError as e:
    st.error(f"The forecast table has the wrong format: {e}")
    st.stop()

st.sidebar.header("Controls")
h = st.sidebar.radio("Forecast horizon", config.HORIZONS,
                     format_func=lambda k: f"{k} day" if k == 1 else f"{k} days")
st.sidebar.caption(f"Target: {target_text(h)}.")
sel = fc[fc["h"] == h]
origins = sorted(sel["origin"].unique())
if not origins:
    st.error(f"No forecasts for h = {h}.")
    st.stop()

n_max = len(origins)
n_min = min(250, n_max)  # the brief requires at least 250 daily forecasts
if n_max > n_min:
    n_eval = st.sidebar.slider("Evaluation window (most recent forecasts)",
                               min_value=n_min, max_value=n_max, value=n_max)
else:
    n_eval = n_max
sel = sel[sel["origin"].isin(origins[-n_eval:])]
window = (sel["target"].min(), sel["target"].max())
st.sidebar.caption(f"{n_eval:,} forecasts of targets from {fmt_date(window[0])} to {fmt_date(window[1])}. "
                   "The full window reproduces the numbers printed by `reproduce.py`.")


# ---------------------------------------------------------------------------
# Scoreboards (computed once per run, shared by the Overview and race tabs)
# ---------------------------------------------------------------------------
def race_rows(race):
    models = config.MEAN_MODELS if race == "mean" else config.VOL_MODELS
    return sel[sel["model"].isin(models)]


def safe_scoreboard(race):
    """Return (rows, board, problem); problem = (kind, message) when no board is available."""
    rows = race_rows(race)
    if rows.empty:
        return rows, None, ("info", f"No {RACE_NAME[race]}-race forecasts at h = {h} yet. "
                                    "They appear here once `python reproduce.py` has written them.")
    try:
        return rows, evaluation.scoreboard(rows, h, race), None
    except NotImplementedError:
        return rows, None, ("info", "Not available yet: `core.evaluation.scoreboard()`.")
    except Exception as e:  # keep the dashboard usable if the evaluation fails on some input
        return rows, None, ("error", f"`core.evaluation.scoreboard()` failed: {type(e).__name__}: {e}")


def show_problem(problem):
    kind, message = problem
    (st.error if kind == "error" else st.info)(message)


races = {race: safe_scoreboard(race) for race in ("mean", "vol")}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def compute(make, *args):
    """Call a function from core; show a note instead of crashing if it is missing or fails."""
    name = f"{make.__module__}.{make.__name__}()"
    try:
        return make(*args)
    except NotImplementedError:
        st.info(f"Not available yet: `{name}`.")
    except Exception as e:  # keep the dashboard usable if a function fails on some input
        st.error(f"`{name}` failed: {type(e).__name__}: {e}")
    return None


def card(name):
    """A white card (bordered container); the key gives it the CSS class st-key-card_<name>."""
    return st.container(border=True, key=f"card_{name}")


def line_chart(series, title, y_title):
    """Single-series time-series chart with the selected evaluation window shaded yellow."""
    fig = go.Figure(go.Scatter(
        x=series.index, y=series.values, mode="lines",
        line=dict(color=INK, width=1.1),
        hovertemplate="%{x|%d %b %Y}<br>%{y:.3f}<extra></extra>",
    ))
    fig.add_vrect(x0=window[0], x1=window[1], fillcolor=WINDOW_SHADE, line_width=0, layer="below",
                  annotation_text="Evaluation window", annotation_position="top left")
    fig.update_layout(title=title, yaxis_title=y_title, height=320, showlegend=False,
                      hovermode="x", margin=dict(l=10, r=10, t=50, b=10))
    return fig


def _norm(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def find_col(board, *names):
    """Column of `board` matching one of `names`, ignoring case, spaces and punctuation."""
    cols = {_norm(c): c for c in board.columns}
    for n in names:
        if _norm(n) in cols:
            return cols[_norm(n)]
    return None


def model_col(board):
    return find_col(board, "model") or board.columns[0]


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
    m_col, score_col = model_col(board), find_col(board, s["col"])
    loss_col, p_col = find_col(board, s["loss"]), find_col(board, "p-value")
    cw_col = find_col(board, "CW p-value")
    if score_col is None or p_col is None:
        return []
    bench = label(config.BENCHMARK[race])
    loss_of = {_norm(label(r[m_col])): r[loss_col] for _, r in board.iterrows()} if loss_col else {}

    out = []
    for _, row in board.iterrows():
        name, score, p = label(row[m_col]), row[score_col], row[p_col]
        if pd.isna(p) or name == bench:
            continue
        if " vs " in name:  # DM test between the two mean models
            a, b = (part.strip() for part in name.split(" vs ", 1))
            la, lb = loss_of.get(_norm(a)), loss_of.get(_norm(b))
            if la is not None and lb is not None and pd.notna(la) and pd.notna(lb) and la != lb:
                win = a if la < lb else b
                out.append(f"**{name}**: {win} has the lower {s['loss']} "
                           f"({min(la, lb):.4f} vs {max(la, lb):.4f}); {significance(p)}.")
            else:
                out.append(f"**{name}**: {significance(p)}.")
            continue
        if pd.isna(score):
            continue
        loses = "" if beats(score, s["kind"]) else f", so {name} loses to the benchmark"
        sentence = f"**{name}**: {score_text(score, race, bench)}{loses}; {significance(p)}"
        if cw_col is not None and pd.notna(row[cw_col]):
            cw = row[cw_col]
            sentence += f"; Clark–West one-sided {p_text(cw)}"
            if (cw < ALPHA) != (p < ALPHA):
                sentence += (", which does" if cw < ALPHA else ", which does not") + \
                            " reject equal accuracy once nesting is taken into account"
        out.append(sentence + ".")
    return out


def styled(board):
    """Scoreboard with model labels, losing scores shaded red and significant p-values in bold."""
    board = board.copy()
    m_col = model_col(board)
    board[m_col] = board[m_col].map(label)
    ratio_cols = [c for c in board.columns if "ratio" in _norm(c)]
    diff_cols = [c for c in board.columns if _norm(c).endswith("diff")]
    p_cols = [c for c in board.columns if _norm(c).endswith("pvalue")]

    def loses_ratio(v):
        return LOSES_SHADE if pd.notna(v) and v > 1 else ""

    def loses_diff(v):
        return LOSES_SHADE if pd.notna(v) and v > 0 else ""

    def bold_if_significant(v):
        return "font-weight: bold" if pd.notna(v) and v < ALPHA else ""

    sty = board.style.format(precision=4, na_rep="–")
    if ratio_cols:
        sty = sty.map(loses_ratio, subset=ratio_cols)
    if diff_cols:
        sty = sty.map(loses_diff, subset=diff_cols)
    if p_cols:
        sty = sty.map(bold_if_significant, subset=p_cols)
    return sty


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
    rows, board, problem = races[race]
    s = SCORE[race]
    with card(f"winner_{race}"):
        st.markdown(f"#### {RACE_TITLE[race]}")
        if problem:
            show_problem(problem)
            return
        m_col, score_col, p_col = model_col(board), find_col(board, s["col"]), find_col(board, "p-value")
        if score_col is None:
            st.info(f"The scoreboard has no `{s['col']}` column.")
            return
        singles = board[~board[m_col].astype(str).str.contains(" vs ")].dropna(subset=[score_col])
        if singles.empty:
            st.info("No scores available.")
            return
        bench = label(config.BENCHMARK[race])
        best = singles.loc[singles[score_col].idxmin()]
        name, score = label(best[m_col]), best[score_col]
        p = best[p_col] if p_col is not None else np.nan

        if name == bench or not beats(score, s["kind"]):
            st.metric(f"Winner by {s['loss']}", bench, help="The benchmark has the lowest loss.")
            st.markdown(f"**No model beats the benchmark ({bench}).**")
            challengers = singles[singles[m_col].map(label) != bench]
            if not challengers.empty:
                runner = challengers.loc[challengers[score_col].idxmin()]
                rp = runner[p_col] if p_col is not None else np.nan
                sig = f"; {significance(rp)}" if pd.notna(rp) else ""
                st.markdown(f"Best challenger: {label(runner[m_col])}, "
                            f"{score_text(runner[score_col], race, bench)}{sig}.")
        else:
            delta = (f"{(score - 1) * 100:+.2f}% {s['loss']} vs {bench}" if s["kind"] == "ratio"
                     else f"{score:+.4f} {s['loss']} vs {bench}")
            st.metric(f"Winner by {s['loss']}", name, delta=delta, delta_color="inverse")
            if pd.notna(p):
                sig = significance(p)
                st.markdown(f"{score_text(score, race, bench)}. {sig[0].upper() + sig[1:]}.")
        st.caption(f"{rows['origin'].nunique():,} forecasts, h = {h}. DM loss: "
                   f"{'squared error' if race == 'mean' else 'QLIKE'}.")


def significant_wins():
    """(number of models that beat their benchmark at the 5% level, number of models compared)."""
    wins = total = 0
    for race, (_, board, problem) in races.items():
        if problem:
            continue
        s = SCORE[race]
        m_col, score_col, p_col = model_col(board), find_col(board, s["col"]), find_col(board, "p-value")
        if score_col is None or p_col is None:
            continue
        names = board[m_col].astype(str)
        rivals = board[(names != config.BENCHMARK[race]) & ~names.str.contains(" vs ")]
        total += len(rivals)
        wins += int(sum(beats(sc, s["kind"]) and p < ALPHA
                        for sc, p in zip(rivals[score_col], rivals[p_col])))
    return wins, total


def kpi_row():
    """Headline numbers at the top of the Overview (rule: key metrics first)."""
    wins, total = significant_wins()
    cols = st.columns(4)
    items = [
        ("Trading days", f"{len(data):,}" if data is not None else "–",
         f"{fmt_date(data.index[0])} to {fmt_date(data.index[-1])}" if data is not None else ""),
        ("Forecasts evaluated", f"{n_eval:,}", f"h = {h}, {fmt_date(window[0])} to {fmt_date(window[1])}"),
        ("Forecasters", f"{len(config.MEAN_MODELS) + len(config.VOL_MODELS)}",
         f"{len(config.MEAN_MODELS)} return · {len(config.VOL_MODELS)} variance"),
        ("Significant wins", f"{wins} of {total}" if total else "–",
         "vs benchmark · DM test, 5%"),
    ]
    for col, (name, value, note) in zip(cols, items):
        with col, card(f"kpi_{_norm(name)}"):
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
    st.plotly_chart(fig, key=f"fc_{race}")
    st.caption("Click a name in the legend to show or hide a model; choose “Full window” to see every forecast.")


def race_tab(race):
    rows, board, problem = races[race]
    if rows.empty:
        show_problem(problem)
        return
    n_missing = int(rows["forecast"].isna().sum())
    if n_missing:
        st.warning(f"{n_missing} forecasts are missing (NaN) in this window, e.g. from estimation failures: "
                   f"{rows.loc[rows['forecast'].isna(), 'model'].map(label).unique().tolist()}.")

    with card(f"score_{race}"):
        st.subheader("Scoreboard")
        if problem:
            show_problem(problem)
        else:
            st.dataframe(styled(board), hide_index=True, placeholder="–")
            st.caption(f"Benchmark: {label(config.BENCHMARK[race])}. {SCOREBOARD_NOTE[race]}")
            for sentence in verdicts(board, race):
                st.markdown(f"- {sentence}")
            st.download_button("Download scoreboard (CSV)", board.to_csv(index=False).encode("utf-8"),
                               file_name=f"scoreboard_{race}_h{h}_n{n_eval}.csv", mime="text/csv",
                               key=f"download_{race}")

    with card(f"cumloss_{race}"):
        st.subheader("Cumulative loss differential")
        fig = compute(plots.plot_cum_loss_diff, rows, h, race)
        if fig is not None:
            st.plotly_chart(fig, key=f"cum_{race}")

    with card(f"forecasts_{race}"):
        st.subheader("Forecasts against realised values")
        fig = compute(plots.plot_forecasts, rows, h, race)
        if fig is not None:
            show_forecast_chart(fig, rows, race)

    with card(f"tests_{race}"):
        st.subheader("Further tests")
        tests = compute(evaluation.further_tests, rows, h, race)
        if tests is not None:
            st.dataframe(styled(tests), hide_index=True, placeholder="–")
            st.caption(FURTHER_NOTE[race])
    with st.expander("Forecast data"):
        st.dataframe(rows.assign(model=rows["model"].map(label)), hide_index=True, placeholder="–")


# ---------------------------------------------------------------------------
# Models tab: estimation-window tables written by core/models_mean.py and core/models_vol.py
# ---------------------------------------------------------------------------
def models_tab():
    est = ""
    if data is not None:
        n_est = config.n_estimation(len(data))
        est = f" ({fmt_date(data.index[0])} to {fmt_date(data.index[n_est - 1])}, {n_est:,} days)"
    st.caption(f"All tables are estimated on the estimation window only{est}. "
               "The selected specifications are then kept fixed in the rolling forecasts.")
    order = f"ARIMA{tuple(mm.ARIMA_ORDER)}"
    col = dict(zip(("mean", "vol"), st.columns(2)))
    with col["mean"]:
        st.markdown(f"#### Mean models  \nForecasts use OLS on lagged Δ2-year yield and ΔVIX, and **{order}**.")
    with col["vol"]:
        st.markdown(f"#### Variance models  \nForecasts use **{mv.GARCH_NAME}** with zero mean.")

    shown = set()
    for stem, (side, title, note) in MODEL_TABLES.items():
        p = config.OUTPUTS / f"{stem}.csv"
        if not p.exists():
            continue
        shown.add(stem)
        with col[side], card(f"table_{stem}"):
            st.markdown(f"**{title}**")
            st.dataframe(read_csv(p).style.format(precision=4), hide_index=True, placeholder="–")
            if note:
                st.caption(note)

    others = sorted(p for p in config.OUTPUTS.glob("*.csv")
                    if p.stem not in shown and not p.stem.startswith(NOT_MODEL_TABLES))
    for p in others:
        st.markdown(f"**{p.stem.replace('_', ' ').capitalize()}**")
        st.dataframe(read_csv(p).style.format(precision=4), hide_index=True, placeholder="–")
    if not shown and not others:
        st.info("No estimation-window tables in outputs/ yet. Run `python reproduce.py`.")


# ---------------------------------------------------------------------------
# "Beat the model" game: forecast the next day's return against the mean models
# ---------------------------------------------------------------------------
def game_table():
    """h = 1 mean-race forecasts at origins where every mean model has a forecast and history exists."""
    one = fc[(fc["h"] == 1) & fc["model"].isin(config.MEAN_MODELS)].dropna(subset=["forecast", "actual"])
    wide = one.pivot_table(index="origin", columns="model", values="forecast")
    wide = wide.dropna(subset=[m for m in config.MEAN_MODELS if m in wide.columns])
    if wide.shape[1] < len(config.MEAN_MODELS):
        return None
    wide = wide.join(one.groupby("origin")[["target", "actual"]].first())
    return wide[wide.index.isin(data.index)] if data is not None else None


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
                        "Ratio to random walk": [rmse[p] / rw if rw > 0 else np.nan for p in players]})
    return out.sort_values("RMSE").reset_index(drop=True)


def read_leaderboard():
    if not LEADERBOARD.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(LEADERBOARD)
    except Exception:
        return pd.DataFrame()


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
    colors = [INK] * (len(hist) - 1) + [CORAL]      # today's return in the accent colour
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
    if data is None:
        st.info("Data snapshot not found. Run `python -m core.data`.")
        return
    table = game_table()
    if table is None or table.empty:
        st.info("The game needs h = 1 forecasts from every mean model.")
        return

    if "game_rounds" not in st.session_state:
        st.button("Start a new game", on_click=start_game, args=(table.index.to_numpy(),), type="primary")
    else:
        rounds, i, log = st.session_state.game_rounds, st.session_state.game_i, st.session_state.game_log
        origin = pd.Timestamp(rounds[i])
        row = table.loc[origin]
        st.markdown(f"**Round {i + 1} of {len(rounds)}**")
        fig, hist = history_chart(origin)
        st.plotly_chart(fig, key=f"game_hist_{i}")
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
            st.subheader("Final ranking" if finished else f"Running score after {len(log)} rounds")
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

    st.subheader("Leaderboard")
    lb = read_leaderboard()
    if lb.empty:
        st.caption("No saved scores yet.")
    else:
        st.dataframe(lb.sort_values("Ratio to random walk").head(10).style.format(precision=3, subset=[
            c for c in lb.columns if lb[c].dtype.kind == "f"]), hide_index=True, placeholder="–")
        st.caption("Ranked by RMSE relative to the random walk on the same rounds, "
                   "so players who drew calm or volatile days are compared fairly.")


# ---------------------------------------------------------------------------
# Method: forecast design, models, losses and tests (as implemented in core/)
# ---------------------------------------------------------------------------
def method_tab():
    if data is not None:
        n_est = config.n_estimation(len(data))
        split = (f"estimation window {fmt_date(data.index[0])} to {fmt_date(data.index[n_est - 1])} "
                 f"({n_est:,} days), evaluation window the remaining {len(data) - n_est:,} days")
    else:
        split = f"estimation window = first {1 - config.EVAL_SHARE:.0%} of the sample"
    scheme = (f"a rolling window of the last {config.WINDOW_LENGTH:,} days" if config.WINDOW_SCHEME == "rolling"
              else "an expanding window")
    p, _, q = mm.ARIMA_ORDER

    st.subheader("Forecast design")
    st.markdown(
        f"- Sample split: {split}. The ARIMA order and the GARCH specification are chosen on the "
        "estimation window only and then kept fixed.\n"
        f"- At every forecast origin $t$ the models use {scheme}, up to and including day $t$. They are "
        f"re-estimated every {config.REFIT_EVERY} origins; in between, the last estimates are kept and "
        "only the data window moves forward.\n"
        f"- Horizons $h \\in \\{{{', '.join(map(str, config.HORIZONS))}\\}}$, with cumulative targets:")
    st.latex(r"r_{t+1:t+h} = \sum_{j=1}^{h} r_{t+j}, \qquad RV_{t+1:t+h} = \sum_{j=1}^{h} r_{t+j}^{2},"
             r"\qquad r_t = 100 \ln(S_t / S_{t-1})")

    st.subheader("Mean race")
    st.markdown("OLS, estimated directly for each horizon, with regressors known at the noon fixing of day "
                "$t$ (changes between the US closes of days $t-2$ and $t-1$) and HAC standard errors:")
    st.latex(r"r_{t+1:t+h} = \beta_0 + \beta_1 \Delta y_t + \beta_2 \Delta \mathrm{VIX}_t + \varepsilon_{t+1:t+h}")
    st.markdown(f"ARIMA$(p, 0, q)$ on daily returns, $p, q \\le 3$. The order with the lowest AIC among the "
                f"fits that converge on the estimation window is **ARIMA({p}, 0, {q})**. The $h$-day "
                "forecast is the sum of the $h$ forecasts.")
    st.latex(r"\phi(L)(r_t - \mu) = \theta(L)\,\varepsilon_t")
    if (p, q) == (0, 0):
        st.caption("With p = q = 0 the ARIMA model is a constant mean, estimated by maximum likelihood "
                   "on each rolling window; it is therefore close to the historical-mean benchmark.")
    st.markdown("Benchmarks: random walk (zero return), $\\hat r_{t+1:t+h} = 0$, and the historical mean of "
                "the rolling window, $\\hat r_{t+1:t+h} = h\\,\\bar r_t$.")

    st.subheader("Volatility race")
    st.markdown(f"BIC on the estimation window selects **{mv.GARCH_NAME}** with a zero mean "
                "(the six candidates are on the Models tab).")
    if mv.GARCH_SPEC["vol"] == "GARCH" and mv.GARCH_SPEC["o"] == 0:
        dist = r"z_t \sim \text{standardised } t_\nu" if mv.GARCH_SPEC["dist"] == "t" else r"z_t \sim N(0,1)"
        st.latex(r"r_t = \varepsilon_t = \sigma_t z_t,\quad "
                 r"\sigma_t^2 = \omega + \alpha\,\varepsilon_{t-1}^2 + \beta\,\sigma_{t-1}^2,\quad " + dist)
    st.markdown("The $h$-day forecast is $\\sum_{j=1}^{h} \\hat\\sigma^2_{t+j|t}$. Benchmarks: zero-mean "
                f"{mv.ROLL_WINDOW}-day rolling variance and EWMA, each multiplied by $h$:")
    st.latex(rf"\hat\sigma^2_{{t+1}} = \frac{{1}}{{{mv.ROLL_WINDOW}}}\sum_{{j=0}}^{{{mv.ROLL_WINDOW - 1}}} "
             rf"r_{{t-j}}^2, \qquad \hat\sigma^2_{{t+1}} = \lambda\,\hat\sigma^2_{{t}} + (1-\lambda)\,r_t^2,"
             rf"\ \lambda = {mv.EWMA_LAMBDA}")

    st.subheader("Loss functions")
    st.latex(r"\mathrm{RMSE} = \sqrt{\tfrac{1}{T}\textstyle\sum_t e_t^2},\quad "
             r"\mathrm{MAE} = \tfrac{1}{T}\textstyle\sum_t |e_t|,\quad e_t = r_{t+1:t+h} - \hat r_{t+1:t+h}")
    st.latex(r"\mathrm{RMSE}_{\mathrm{var}} = \sqrt{\tfrac{1}{T}\textstyle\sum_t (RV_{t+1:t+h} - \hat\sigma^2_t)^2},"
             r"\quad \mathrm{QLIKE} = \tfrac{1}{T}\textstyle\sum_t \left(\ln\hat\sigma^2_t + "
             r"\frac{RV_{t+1:t+h}}{\hat\sigma^2_t}\right)")
    st.markdown("Loss ratio = model loss / benchmark loss; a ratio above one means the model loses to the "
                "naive forecast. QLIKE can be negative, so the volatility race reports the QLIKE "
                "difference (model − benchmark) instead of a ratio.")

    st.subheader("Diebold–Mariano test")
    st.latex(r"d_t = L(e^{\mathrm{model}}_t) - L(e^{\mathrm{bench}}_t),\qquad "
             r"\mathrm{DM} = \frac{\bar d}{\sqrt{\hat\omega / T}},\qquad "
             r"\hat\omega = \hat\gamma_0 + 2\sum_{k=1}^{h-1}\hat\gamma_k")
    st.latex(r"\mathrm{DM}^{*} = \mathrm{DM}\,\sqrt{\frac{T + 1 - 2h + h(h-1)/T}{T}}\ \sim\ t_{T-1}")
    st.markdown("$H_0$: equal predictive accuracy, $E[d_t] = 0$, tested two-sided. $\\hat\\gamma_k$ are "
                "autocovariances of $d_t$; $h-1$ lags because $h$-step errors overlap (Bartlett weights if the "
                "equal-weight estimate is not positive). $L$ is the squared error in the mean race and QLIKE in "
                "the volatility race. A negative statistic favours the model. DM$^*$ is the "
                "Harvey–Leybourne–Newbold small-sample correction.")

    st.subheader("Clark–West test (mean race)")
    st.latex(r"f_t = (e^{\mathrm{bench}}_t)^2 - \left[(e^{\mathrm{model}}_t)^2 - "
             r"(\hat r^{\mathrm{bench}}_t - \hat r^{\mathrm{model}}_t)^2\right],\qquad "
             r"\mathrm{CW} = \frac{\bar f}{\sqrt{\hat\omega_f / T}} \sim N(0, 1)")
    st.markdown("Every mean model nests the zero forecast, and the DM test is undersized for nested models. "
                "The Clark–West test adjusts for this; it is one-sided, and a positive statistic favours the model.")


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
(tab_overview, tab_data, tab_models, tab_mean, tab_vol,
 tab_game, tab_method) = st.tabs(["Overview", "Data", "Models", "Mean race", "Volatility race",
                                  "Beat the model", "Method"])

with tab_overview:
    st.markdown(HERO_HTML, unsafe_allow_html=True)
    kpi_row()
    st.markdown(f"Who wins at **h = {h}** over the selected evaluation window "
                f"({fmt_date(window[0])} to {fmt_date(window[1])}, {n_eval:,} forecasts)? "
                f"Target: {target_text(h)}.")
    col_mean, col_vol = st.columns(2)
    with col_mean:
        winner_card("mean")
    with col_vol:
        winner_card("vol")
    st.caption("Details, all models, the plots and further tests are on the race tabs. Change the horizon or "
               "the window in the sidebar and every number updates.")

with tab_data:
    if data is not None:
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
            st.plotly_chart(line_chart(data["DEXJPUS"], "USD/JPY (yen per dollar)", "JPY per USD"), key="level")
        with card("returns"):
            st.plotly_chart(line_chart(data["r"], "Daily log returns (%)", "%"), key="returns")
        with st.expander("Regressors of the OLS model (dated t − 1)"):
            st.plotly_chart(line_chart(data["dy2"], "Change in the US 2-year yield (bp)", "bp"), key="dy2")
            st.plotly_chart(line_chart(data["dvix"], "Change in the VIX (points)", "points"), key="dvix")
    else:
        st.info("Data snapshot not found. Run `python -m core.data`.")

    with card("table1"):
        st.subheader("Table 1: descriptive statistics of returns (estimation window)")
        table1 = config.OUTPUTS / "table1.csv"
        if table1.exists():
            st.dataframe(read_csv(table1), hide_index=True, placeholder="–")
        else:
            st.info("Table 1 not found. Run `python reproduce.py` or `python -m core.descriptive`.")

with tab_models:
    models_tab()

with tab_mean:
    race_tab("mean")

with tab_vol:
    race_tab("vol")

with tab_game:
    game_tab()

with tab_method:
    method_tab()
