

import sys
import time

import pandas as pd

from core import config, models_mean, models_vol
from core.data import load_data
from core.descriptive import save_table1
from core.evaluation import further_tests, scoreboard
from core.forecast import load_forecasts, run_forecasts
from core.plots import plot_cum_loss_diff, plot_forecasts, save_figure

RACE_TITLE = {"mean": "Mean race", "vol": "Volatility race"}
pd.set_option("display.width", 200)


def estimation_tables():
    """Write the estimation-window tables of A (mean models) and B (variance models) to outputs/."""
    for module in (models_mean, models_vol):
        run = getattr(module, "run_estimation_diagnostics", None)
        if run is None:
            print(f"  {module.__name__}: no run_estimation_diagnostics() yet, skipped.")
            continue
        print(f"\n--- {module.__name__}.run_estimation_diagnostics() ---")
        run()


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


def main():
    start = time.time()
    config.OUTPUTS.mkdir(exist_ok=True)
    eval_only = "--eval" in sys.argv

    data = load_data()
    n_est = config.n_estimation(len(data))
    print(f"Data: {len(data):,} days, {data.index[0].date()} to {data.index[-1].date()} "
          f"(estimation window {n_est:,} days, evaluation window {len(data) - n_est:,} days)")

    print("\nTable 1: descriptive statistics (estimation window)")
    print(save_table1(data).to_string(index=False))

    if eval_only:
        forecasts = load_forecasts()
        print(f"\nEvaluating the existing {config.FORECASTS.relative_to(config.ROOT)} "
              f"({len(forecasts):,} rows)")
    else:
        print("\nEstimation-window tables ...")
        estimation_tables()
        print("\nForecasting ...")
        forecasts = run_forecasts(data)
        forecasts.to_csv(config.FORECASTS, index=False)
        print(f"{len(forecasts):,} forecasts saved to {config.FORECASTS.relative_to(config.ROOT)}")

    evaluate(forecasts)
    print(f"\nFinished in {time.time() - start:.0f} seconds.")


if __name__ == "__main__":
    main()
