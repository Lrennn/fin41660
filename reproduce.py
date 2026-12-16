"""Reproduce every number in the app and the report from the data snapshot.

Run:  python reproduce.py            full run: estimation tables, forecasts, scoreboards, tests, figures
      python reproduce.py --eval     skip estimation and forecasting; evaluate outputs/forecasts.csv

Steps
  1. Load data/usdjpy_snapshot.csv and print the descriptive statistics (core/descriptive.py).
  2. Estimation-window tables of the mean and variance models (ARIMA selection, OLS and GARCH
     estimates, diagnostics), written to outputs/; core/make_fig24.py draws the price, returns
     and ACF of squared returns, core/make_diagnostics_table.py writes the residual diagnostics.
  3. Rolling out-of-sample forecasts at every origin, written to outputs/forecasts.csv.
  4. Scoreboards of both races at every horizon (the numbers shown in the app with the full
     evaluation window), further tests, and the report figures, all written to outputs/.
  5. Robustness checks at h = 1: scoreboards on each half of the evaluation window and without the
     day of GARCH's largest gain, and the key days of GARCH's cumulative gain, written to outputs/.
"""

import runpy
import sys
import time

import pandas as pd

from core import config, models_mean, models_vol
from core.data import load_data
from core.descriptive import save_table1
from core.evaluation import further_tests, loss_series, scoreboard, wide_table
from core.forecast import load_forecasts, run_forecasts
from core.plots import plot_cum_loss_diff, plot_forecasts, save_figure

RACE_TITLE = {"mean": "Mean race", "vol": "Volatility race"}
pd.set_option("display.width", 200)


def estimation_tables():
    """Run run_estimation_diagnostics() of core/models_mean.py and core/models_vol.py: estimation-window tables to outputs/."""
    for module in (models_mean, models_vol):
        run = getattr(module, "run_estimation_diagnostics", None)
        if run is None:
            print(f"  {module.__name__}: no run_estimation_diagnostics() yet, skipped.")
            continue
        print(f"\n--- {module.__name__}.run_estimation_diagnostics() ---")
        run()


REPORT_SCRIPTS = ("core.make_fig24", "core.make_diagnostics_table")


def report_scripts():
    """Run core/make_fig24.py (price, returns and ACF of squared returns) and core/make_diagnostics_table.py (diagnostic_tests.csv)."""
    for name in REPORT_SCRIPTS:
        print(f"\n--- {name} ---")
        runpy.run_module(name, run_name="__main__")


def evaluate(forecasts):
    """Print and save the scoreboards, further tests and figures for every race and horizon."""
    fig_dir = config.OUTPUTS / "figures"
    fig_dir.mkdir(exist_ok=True)
    for h in config.HORIZONS:
        for race in ("mean", "vol"):
            rows = forecasts[forecasts["h"] == h]
            n = rows["origin"].nunique()
            board = scoreboard(rows, h, race)
            board.to_csv(config.OUTPUTS / f"scoreboard_{race}_h{h}.csv", index=False)
            print(f"\n=== {RACE_TITLE[race]}, h = {h}, {n:,} forecasts ===")
            print(board.round(4).to_string(index=False))

            tests = further_tests(rows, h, race)
            tests.to_csv(config.OUTPUTS / f"further_tests_{race}_h{h}.csv", index=False)
            print(f"\n--- Further tests: {RACE_TITLE[race].lower()}, h = {h} ---")
            print(tests.round(4).to_string(index=False))

            save_figure(plot_forecasts(rows, h, race), fig_dir / f"forecasts_{race}_h{h}")
            save_figure(plot_cum_loss_diff(rows, h, race), fig_dir / f"cum_loss_{race}_h{h}")
    print(f"\nFigures saved to {fig_dir.relative_to(config.ROOT)}")


def robustness(forecasts):
    """Print and save the h = 1 robustness checks (robustness_h1.csv and garch_gain_h1.csv)."""
    rows = forecasts[forecasts["h"] == 1]
    losses = loss_series(rows, 1, "vol")
    gain = losses[config.BENCHMARK["vol"]] - losses["garch"]     # daily QLIKE gain of GARCH over the benchmark
    days, half, best = gain.index, len(gain) // 2, gain.idxmax()

    # Scoreboards on each half of the evaluation window and without the day of GARCH's largest gain
    samples = [("first half", days[:half], ("mean", "vol")),
               ("second half", days[half:], ("mean", "vol")),
               (f"without {best.date()}", days.drop(best), ("vol",))]
    parts = []
    for name, keep, races in samples:
        for race in races:
            ratio = "RMSE ratio" if race == "mean" else "Var RMSE ratio"
            board = scoreboard(rows[rows["origin"].isin(keep)], 1, race).dropna(subset=[ratio, "DM stat"])
            parts.append(board.rename(columns={ratio: "loss ratio"}).assign(
                sample=name, first=keep[0].date(), last=keep[-1].date(), race=race))
    table = pd.concat(parts)[["sample", "first", "last", "race", "model", "loss ratio", "QLIKE diff",
                              "DM stat", "p-value"]]
    table.to_csv(config.OUTPUTS / "robustness_h1.csv", index=False)
    print("\n=== Robustness of the h = 1 scoreboards ===")
    print(table.round(4).to_string(index=False))

    # Key days of GARCH's cumulative QLIKE gain
    total = gain.cumsum()
    trough = total.idxmin()
    key_days = {"peak before the low": total[:trough].idxmax(), "largest daily loss": gain.idxmin(),
                "end of 2022": total[:"2022"].index[-1], "low": trough,
                "largest daily gain": best, "last forecast": days[-1]}
    on = list(key_days.values())
    path = wide_table(rows, 1, config.VOL_MODELS).loc[on].reset_index()
    path.insert(0, "day", list(key_days))
    path["daily gain"], path["cumulative gain"] = gain[on].values, total[on].values
    path.to_csv(config.OUTPUTS / "garch_gain_h1.csv", index=False)
    print("\n--- GARCH's QLIKE gain over the rolling variance, h = 1 ---")
    print(path.round(4).to_string(index=False))


def main():
    start = time.time()
    config.OUTPUTS.mkdir(exist_ok=True)
    eval_only = "--eval" in sys.argv

    data = load_data()
    n_est = config.n_estimation(len(data))
    print(f"Data: {len(data):,} days, {data.index[0].date()} to {data.index[-1].date()} "
          f"(estimation window {n_est:,} days, evaluation window {len(data) - n_est:,} days)")

    print("\nDescriptive statistics of returns (estimation window)")
    print(save_table1(data).to_string(index=False))

    if eval_only:
        forecasts = load_forecasts()
        print(f"\nEvaluating the existing {config.FORECASTS.relative_to(config.ROOT)} "
              f"({len(forecasts):,} rows)")
    else:
        print("\nEstimation-window tables ...")
        estimation_tables()
        report_scripts()
        print("\nForecasting ...")
        forecasts = run_forecasts(data)
        forecasts.to_csv(config.FORECASTS, index=False)
        print(f"{len(forecasts):,} forecasts saved to {config.FORECASTS.relative_to(config.ROOT)}")

    evaluate(forecasts)
    robustness(forecasts)
    print(f"\nFinished in {time.time() - start:.0f} seconds.")


if __name__ == "__main__":
    main()
