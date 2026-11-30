"""Reproduce every number in the app and the report from the data snapshot.

Run:  python reproduce.py
"""

import time

from core import config
from core.data import load_data
from core.descriptive import save_table1
from core.evaluation import scoreboard
from core.forecast import run_forecasts


def main():
    start = time.time()
    config.OUTPUTS.mkdir(exist_ok=True)

    data = load_data()
    n_est = config.n_estimation(len(data))
    print(f"Data: {len(data):,} days, {data.index[0].date()} to {data.index[-1].date()} "
          f"(estimation window {n_est:,} days, evaluation window {len(data) - n_est:,} days)")

    print("\nTable 1: descriptive statistics (estimation window)")
    print(save_table1(data).to_string(index=False))

    print("\nForecasting ...")
    forecasts = run_forecasts(data)
    print(f"{len(forecasts):,} forecasts saved to {config.FORECASTS.relative_to(config.ROOT)}")

    for h in config.HORIZONS:
        for race in ("mean", "vol"):
            board = scoreboard(forecasts, h, race)
            board.to_csv(config.OUTPUTS / f"scoreboard_{race}_h{h}.csv", index=False)
            print(f"\n=== {'Mean' if race == 'mean' else 'Volatility'} race, h = {h} ===")
            print(board.round(4).to_string(index=False))

    print(f"\nFinished in {time.time() - start:.0f} seconds.")


if __name__ == "__main__":
    main()
