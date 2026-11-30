"""Streamlit dashboard for the USD/JPY forecasting horserace.

Run:  streamlit run app.py

The app reads the forecasts written by reproduce.py and recomputes every scoreboard
with core.evaluation, so its numbers match reproduce.py by construction.
"""

import math
import re
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import config, evaluation, plots
from core.forecast import load_forecasts

LINE_COLOR = "#1F3864"                    # theme primary colour (.streamlit/config.toml)
WINDOW_SHADE = "rgba(128, 128, 128, 0.18)"
LOSES_SHADE = "background-color: rgba(200, 40, 40, 0.15)"
ALPHA = 0.05
RACE_NAME = {"mean": "mean", "vol": "volatility"}
RACE_TITLE = {"mean": "Mean race", "vol": "Volatility race"}
# Loss compared by the Diebold-Mariano test in each race (core/evaluation.py).
# Verdicts and winners use the ratio of this loss, so the ratio and the p-value refer to the same loss.
DM_LOSS = {"mean": "RMSE", "vol": "QLIKE"}
# Estimation-window tables shown elsewhere or not meant for the Models tab.
NOT_MODEL_TABLES = ("forecasts", "scoreboard", "table1")

# "Beat the model" game
GAME_ROUNDS = 10
HISTORY_DAYS = 60
LEADERBOARD = config.ROOT / "leaderboard.csv"   # local file, not part of the results (.gitignore)
YOU = "You"

st.set_page_config(page_title="USD/JPY Forecasting Horserace", layout="wide")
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
    return config.MODEL_LABELS.get(model, model)


def fmt_date(ts):
    return pd.Timestamp(ts).strftime("%Y-%m-%d")


def target_text(h):
    """What is forecast at horizon h (must match core/forecast.py)."""
    if h == 1:
        return "the next day's return r(t+1); variance target r(t+1)²"
    return f"the cumulative {h}-day return r(t+1) + … + r(t+{h}); variance target its square"


# ---------------------------------------------------------------------------
# Data, forecasts and sidebar controls
# ---------------------------------------------------------------------------
data = read_csv(config.SNAPSHOT, index_col=0, parse_dates=True) if config.SNAPSHOT.exists() else None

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
    except Exception as e:  # keep the dashboard usable while a teammate's code is unfinished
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
    except Exception as e:  # keep the dashboard usable while a teammate's code is unfinished
        st.error(f"`{name}` failed: {type(e).__name__}: {e}")
    return None


def line_chart(series, title, y_title):
    """Single-series time-series chart with the selected evaluation window shaded grey."""
    fig = go.Figure(go.Scatter(
        x=series.index, y=series.values, mode="lines",
        line=dict(color=LINE_COLOR, width=1.2),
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


def p_value_col(board):
    return find_col(board, "p-value", "p value", "DM p-value", "DM p", "p")


def significance(p):
    p_text = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
    return f"the difference is {'' if p < ALPHA else 'not '}significant at the 5% level (DM {p_text})"


def pct_text(ratio):
    pct = abs(1 - ratio) * 100
    return f"{pct:.2f}%" if pct < 1 else f"{pct:.1f}%"


def verdicts(board, race):
    """One plain-English sentence per model, from the scoreboard's loss ratio and DM p-value."""
    loss = DM_LOSS[race]
    m_col = model_col(board)
    ratio_col = find_col(board, f"{loss} ratio")
    loss_col = find_col(board, loss)
    p_col = p_value_col(board)
    if ratio_col is None or p_col is None:
        return []

    bench = label(config.BENCHMARK[race])
    loss_of = {}
    if loss_col is not None:
        for _, row in board.iterrows():
            loss_of[_norm(label(row[m_col]))] = row[loss_col]

    out = []
    for _, row in board.iterrows():
        name, ratio, p = label(row[m_col]), row[ratio_col], row[p_col]
        if pd.isna(p) or name == bench:
            continue
        if " vs " in name:  # pairwise comparison, e.g. "OLS vs ARIMA"
            a, b = (part.strip() for part in name.split(" vs ", 1))
            la, lb = loss_of.get(_norm(label(a))), loss_of.get(_norm(label(b)))
            if la is not None and lb is not None and pd.notna(la) and pd.notna(lb) and la != lb:
                win = a if la < lb else b
                out.append(f"**{name}**: {label(win)} has the lower {loss} "
                           f"({min(la, lb):.4f} vs {max(la, lb):.4f}); {significance(p)}.")
            else:
                out.append(f"**{name}**: {significance(p)}.")
        elif pd.notna(ratio):
            if ratio < 1:
                out.append(f"**{name}**: {loss} {pct_text(ratio)} lower than {bench}; {significance(p)}.")
            elif ratio > 1:
                out.append(f"**{name}**: {loss} {pct_text(ratio)} higher than {bench}, "
                           f"so {name} loses to the benchmark; {significance(p)}.")
            else:
                out.append(f"**{name}**: same {loss} as {bench}; {significance(p)}.")
    return out


def styled(board):
    """Scoreboard with model labels, ratios above one shaded red and significant p-values in bold."""
    board = board.copy()
    m_col = model_col(board)
    board[m_col] = board[m_col].map(label)
    ratio_cols = [c for c in board.columns if "ratio" in _norm(c)]
    p_col = p_value_col(board)

    def loses(v):
        return LOSES_SHADE if pd.notna(v) and v > 1 else ""

    def bold_if_significant(v):
        return "font-weight: bold" if pd.notna(v) and v < ALPHA else ""

    sty = board.style.format(precision=4, na_rep="–")
    if ratio_cols:
        sty = sty.map(loses, subset=ratio_cols)
    if p_col is not None:
        sty = sty.map(bold_if_significant, subset=[p_col])
    return sty


# ---------------------------------------------------------------------------
# Overview: the winner of each race
# ---------------------------------------------------------------------------
def winner_card(race):
    rows, board, problem = races[race]
    with st.container(border=True):
        st.markdown(f"#### {RACE_TITLE[race]}")
        if problem:
            show_problem(problem)
            return
        loss = DM_LOSS[race]
        m_col, ratio_col, p_col = model_col(board), find_col(board, f"{loss} ratio"), p_value_col(board)
        if ratio_col is None:
            st.info(f"The scoreboard has no `{loss} ratio` column.")
            return
        singles = board[~board[m_col].astype(str).str.contains(" vs ")].dropna(subset=[ratio_col])
        if singles.empty:
            st.info("No loss ratios available.")
            return
        bench = label(config.BENCHMARK[race])
        best = singles.loc[singles[ratio_col].idxmin()]
        name, ratio = label(best[m_col]), best[ratio_col]
        p = best[p_col] if p_col is not None else np.nan

        if name == bench or ratio >= 1:
            challengers = singles[singles[m_col].map(label) != bench]
            st.metric(f"Winner by {loss}", bench, help="The benchmark has the lowest loss.")
            st.markdown(f"**No model beats the benchmark ({bench}).**")
            if not challengers.empty:
                runner = challengers.loc[challengers[ratio_col].idxmin()]
                rp = runner[p_col] if p_col is not None else np.nan
                sig = f"; {significance(rp)}" if pd.notna(rp) else ""
                st.markdown(f"Best challenger: {label(runner[m_col])}, {loss} ratio "
                            f"{runner[ratio_col]:.4f}{sig}.")
        else:
            st.metric(f"Winner by {loss}", name, delta=f"{(ratio - 1) * 100:+.2f}% {loss} vs {bench}",
                      delta_color="inverse")
            if pd.notna(p):
                s = significance(p)
                st.markdown(f"{loss} ratio {ratio:.4f}. {s[0].upper() + s[1:]}.")
        st.caption(f"{rows['origin'].nunique():,} forecasts, h = {h}. DM loss: "
                   f"{'squared error' if race == 'mean' else 'QLIKE'}.")


# ---------------------------------------------------------------------------
# Race tabs
# ---------------------------------------------------------------------------
def race_tab(race):
    rows, board, problem = races[race]
    if rows.empty:
        show_problem(problem)
        return
    n_missing = int(rows["forecast"].isna().sum())
    if n_missing:
        st.warning(f"{n_missing} forecasts are missing (NaN) in this window, e.g. from estimation failures: "
                   f"{rows.loc[rows['forecast'].isna(), 'model'].map(label).unique().tolist()}.")

    st.subheader("Scoreboard")
    if problem:
        show_problem(problem)
    else:
        st.dataframe(styled(board), hide_index=True)
        st.caption(f"Benchmark: {label(config.BENCHMARK[race])}. Ratios are model loss / benchmark loss; "
                   f"red = above one, the model loses to the benchmark. Bold p-value = significant at 5%. "
                   f"The DM test compares {'squared errors' if race == 'mean' else 'QLIKE losses'}.")
        for sentence in verdicts(board, race):
            st.markdown(f"- {sentence}")
        st.download_button("Download scoreboard (CSV)", board.to_csv(index=False).encode("utf-8"),
                           file_name=f"scoreboard_{race}_h{h}_n{n_eval}.csv", mime="text/csv",
                           key=f"download_{race}")

    st.subheader("Cumulative loss differential")
    fig = compute(plots.plot_cum_loss_diff, rows, h, race)
    if fig is not None:
        st.plotly_chart(fig, key=f"cum_{race}")
    st.subheader("Forecasts against realised values")
    fig = compute(plots.plot_forecasts, rows, h, race)
    if fig is not None:
        st.plotly_chart(fig, key=f"fc_{race}")
    with st.expander("Forecast data"):
        st.dataframe(rows.assign(model=rows["model"].map(label)), hide_index=True)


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
    fig = go.Figure(go.Bar(x=np.arange(-len(hist) + 1, 1), y=hist.values, marker_color=LINE_COLOR,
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
            st.dataframe(this_round.sort_values("Squared error").style.format(precision=4), hide_index=True)
            if i + 1 < len(rounds):
                st.button("Next round", on_click=next_round, type="primary")

        if log:
            scores = game_scores(log)
            finished = st.session_state.game_revealed and i + 1 == len(rounds)
            st.subheader("Final ranking" if finished else f"Running score after {len(log)} rounds")
            st.dataframe(scores.style.format(precision=4), hide_index=True)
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
            c for c in lb.columns if lb[c].dtype.kind == "f"]), hide_index=True)
        st.caption("Ranked by RMSE relative to the random walk on the same rounds, "
                   "so players who drew calm or volatile days are compared fairly.")


# ---------------------------------------------------------------------------
# Method: forecast design, models, losses and the Diebold-Mariano test
# ---------------------------------------------------------------------------
# --- DELETE BEFORE SUBMISSION ------------------------------------------------
# Confirm with the owners and edit if needed:
#   B: h-day target = cumulative return; benchmark definitions; window scheme (read from config).
#   A: OLS uses dy2 and dvix of row t to forecast r(t+1).
#   C: QLIKE form, sign of d_t (positive = model better), HAC weights, HLN correction.
# -----------------------------------------------------------------------------
def method_tab():
    if data is not None:
        n_est = config.n_estimation(len(data))
        split = (f"estimation window {fmt_date(data.index[0])} to {fmt_date(data.index[n_est - 1])} "
                 f"({n_est:,} days), evaluation window the remaining {len(data) - n_est:,} days")
    else:
        split = f"estimation window = first {1 - config.EVAL_SHARE:.0%} of the sample"
    scheme = (f"a rolling window of {config.WINDOW_LENGTH:,} days" if config.WINDOW_SCHEME == "rolling"
              else "an expanding window")

    st.subheader("Forecast design")
    st.markdown(
        f"- Sample split: {split}. ARIMA orders and the GARCH specification are chosen on the estimation "
        "window only and then kept fixed.\n"
        f"- At every forecast origin $t$ the models use {scheme}; they are re-estimated every "
        f"{config.REFIT_EVERY} origins, with parameters held fixed in between.\n"
        f"- Horizons $h \\in \\{{{', '.join(map(str, config.HORIZONS))}\\}}$. The $h$-day target and its "
        "variance proxy are:")
    st.latex(r"r_{t+1:t+h} = \sum_{j=1}^{h} r_{t+j}, \qquad \text{variance proxy } r_{t+1:t+h}^{2},"
             r"\qquad r_t = 100 \ln(S_t / S_{t-1})")

    st.subheader("Mean race")
    st.markdown("OLS with regressors known at the noon fixing of day $t$ (US closes of day $t-1$):")
    st.latex(r"r_{t+1} = \beta_0 + \beta_1 \Delta y^{(2)}_{t-1} + \beta_2 \Delta \mathrm{VIX}_{t-1}"
             r" + \varepsilon_{t+1}")
    st.markdown("ARIMA$(p, 0, q)$ on returns, with the order chosen on the estimation window:")
    st.latex(r"\phi(L)(r_t - \mu) = \theta(L)\,\varepsilon_t")
    st.markdown("Benchmarks: random walk $\\hat r_{t+1:t+h} = 0$ and the historical mean of the "
                "estimation window at the origin, $\\hat r_{t+1:t+h} = h\\,\\bar r_t$.")

    st.subheader("Volatility race")
    st.markdown("GARCH (the specification chosen by BIC is shown on the Models tab), e.g. GARCH(1,1):")
    st.latex(r"r_t = \mu + \varepsilon_t,\quad \varepsilon_t = \sigma_t z_t,\quad "
             r"\sigma_t^2 = \omega + \alpha\,\varepsilon_{t-1}^2 + \beta\,\sigma_{t-1}^2")
    st.markdown("Benchmarks: 60-day rolling variance and EWMA:")
    st.latex(r"\hat\sigma^2_{t+1} = \frac{1}{60}\sum_{j=0}^{59} r_{t-j}^2, \qquad "
             r"\hat\sigma^2_{t+1} = \lambda\,\hat\sigma^2_{t} + (1-\lambda)\,r_t^2,\ \lambda = 0.94")

    st.subheader("Loss functions")
    st.latex(r"\mathrm{RMSE} = \sqrt{\tfrac{1}{T}\textstyle\sum_t e_t^2},\quad "
             r"\mathrm{MAE} = \tfrac{1}{T}\textstyle\sum_t |e_t|,\quad e_t = r_{t+1:t+h} - \hat r_{t+1:t+h}")
    st.latex(r"\mathrm{RMSE}_{\mathrm{var}} = \sqrt{\tfrac{1}{T}\textstyle\sum_t (r^2_{t+1:t+h} - \hat\sigma^2_t)^2},"
             r"\quad \mathrm{QLIKE} = \tfrac{1}{T}\textstyle\sum_t \left(\ln\hat\sigma^2_t + "
             r"\frac{r^2_{t+1:t+h}}{\hat\sigma^2_t}\right)")
    st.markdown("Loss ratio = model loss / benchmark loss; a ratio above one means the model loses "
                "to the naive forecast.")

    st.subheader("Diebold–Mariano test")
    st.latex(r"d_t = L(e^{\mathrm{bench}}_t) - L(e^{\mathrm{model}}_t),\qquad "
             r"\mathrm{DM} = \frac{\bar d}{\sqrt{\hat\omega / T}},\qquad "
             r"\hat\omega = \hat\gamma_0 + 2\sum_{k=1}^{h-1}\hat\gamma_k")
    st.latex(r"\mathrm{DM}^{*} = \mathrm{DM}\,\sqrt{\frac{T + 1 - 2h + h(h-1)/T}{T}}"
             r"\ \sim\ t_{T-1}")
    st.markdown("$H_0$: equal predictive accuracy, $E[d_t] = 0$. $\\hat\\gamma_k$ are autocovariances of "
                "$d_t$; $h-1$ lags because $h$-step errors overlap. Positive values favour the model. "
                "$L$ is the squared error in the mean race and QLIKE in the volatility race; "
                "DM$^*$ is the Harvey–Leybourne–Newbold small-sample correction.")


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
(tab_overview, tab_data, tab_models, tab_mean, tab_vol,
 tab_game, tab_method) = st.tabs(["Overview", "Data", "Models", "Mean race", "Volatility race",
                                  "Beat the model", "Method"])

with tab_overview:
    st.markdown(f"Who wins at **h = {h}** over the selected evaluation window "
                f"({fmt_date(window[0])} to {fmt_date(window[1])}, {n_eval:,} forecasts)? "
                f"Target: {target_text(h)}.")
    col_mean, col_vol = st.columns(2)
    with col_mean:
        winner_card("mean")
    with col_vol:
        winner_card("vol")
    st.caption("Details, all models and the plots are on the race tabs. Change the horizon or the "
               "window in the sidebar and every number updates.")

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
        st.plotly_chart(line_chart(data["DEXJPUS"], "USD/JPY (yen per dollar)", "JPY per USD"), key="level")
        st.plotly_chart(line_chart(data["r"], "Daily log returns (%)", "%"), key="returns")
        with st.expander("Regressors of the OLS model (dated t − 1)"):
            st.plotly_chart(line_chart(data["dy2"], "Change in the US 2-year yield (bp)", "bp"), key="dy2")
            st.plotly_chart(line_chart(data["dvix"], "Change in the VIX (points)", "points"), key="dvix")
    else:
        st.info("Data snapshot not found. Run `python -m core.data`.")

    st.subheader("Table 1: descriptive statistics of returns (estimation window)")
    table1 = config.OUTPUTS / "table1.csv"
    if table1.exists():
        st.dataframe(read_csv(table1), hide_index=True)
    else:
        st.info("Table 1 not found. Run `python reproduce.py` or `python -m core.descriptive`.")

with tab_models:
    st.caption("All tables below are estimated on the estimation window only.")
    tables = sorted(p for p in config.OUTPUTS.glob("*.csv") if not p.stem.startswith(NOT_MODEL_TABLES))
    if tables:
        for p in tables:
            st.subheader(p.stem.replace("_", " ").capitalize())
            st.dataframe(read_csv(p), hide_index=True)
    else:
        st.info("No estimation-window tables in outputs/ yet.")

with tab_mean:
    race_tab("mean")

with tab_vol:
    race_tab("vol")

with tab_game:
    game_tab()

with tab_method:
    method_tab()
