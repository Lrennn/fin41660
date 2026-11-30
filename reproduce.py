"""
reproduce.py - rebuild every number in the app and the report from scratch.

Owner: Role C.  Task Guide: I3.
Run it:  Terminal -> New Terminal, then type   python reproduce.py

While the project is being built, it reports which parts are not written yet, so it doubles as a
progress check. When everything is done it prints all four scoreboards and saves them in outputs/.
"""

import inspect
import sys
import time

from core import config, data as data_mod, evaluation, forecast, models_mean, models_vol, plots
from core.data import load_data
from core.evaluation import scoreboard
from core.forecast import run_forecasts

start = time.time()
missing = []

# ------------------------------------------------------------------ progress check
TRACKED = [
    ("A", "D1", data_mod.download_fred), ("A", "D1", data_mod.download_all), ("A", "D2-D4", data_mod.build_snapshot),
    ("A", "M4", models_mean.fit_mean), ("A", "M4", models_mean.predict_mean),
    ("B", "M7", models_vol.fit_vol), ("B", "M7", models_vol.predict_vol),
    ("B", "M8", forecast.realised), ("B", "M8", forecast.run_forecasts),
    ("C", "E2", evaluation.squared_errors), ("C", "E3", evaluation.qlike_losses),
    ("C", "E2", evaluation.rmse), ("C", "E2", evaluation.mae), ("C", "E3", evaluation.qlike),
    ("C", "E5", evaluation.dm_test), ("C", "E7", evaluation.scoreboard),
    ("C", "E7", plots.plot_forecasts), ("C", "E7", plots.plot_cum_loss_diff),
]
print("0) Progress")
for role, task, fn in TRACKED:
    done = "NotImplementedError(" not in inspect.getsource(fn)
    print(f"   [{'written' if done else 'to do  '}] Role {role}  {task:<6} {fn.__module__}.{fn.__name__}()")
print()


def step(label, fn, *args, **kwargs):
    """Run one step; if its code is not written yet, note it and carry on."""
    try:
        return fn(*args, **kwargs)
    except NotImplementedError as e:
        print(f"  [not done yet] {label}: {e}")
        missing.append(label)
        return None


print("1) Data")
data = step("data", load_data)
if data is not None:
    print(f"   {len(data):,} days, {data.index[0].date()} to {data.index[-1].date()}; "
          f"estimation window = first {config.n_estimation(len(data)):,} days")

print("2) Forecasts")
forecasts = step("forecasts", run_forecasts, data) if data is not None else None
if data is None:
    print("   skipped: needs data first")
if forecasts is not None:
    print(f"   {len(forecasts):,} forecast rows saved to {config.FORECASTS.relative_to(config.ROOT)}")

print("3) Scoreboards")
if forecasts is not None:
    for h in config.HORIZONS:
        for race in ("mean", "vol"):
            board = step(f"scoreboard {race} h={h}", scoreboard, forecasts, h, race)
            if board is not None:
                print(f"\n=== {race} race, h = {h} ===")
                print(board.round(4).to_string(index=False))
                board.to_csv(config.OUTPUTS / f"scoreboard_{race}_h{h}.csv", index=False)
else:
    print("   skipped: needs forecasts first")

print(f"\nFinished in {time.time() - start:.0f} seconds.")
if missing:
    print(f"NOT COMPLETE - parts still to write: {', '.join(missing)}")
    sys.exit(1)
print("ALL STEPS COMPLETE - these are the numbers for the app, the report and the video.")
