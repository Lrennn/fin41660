"""Sanity checks on the data snapshot.

Run:  python _delete_before_submission/check_data.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import config  # noqa: E402
from core.data import load_data  # noqa: E402

data = load_data()
dropped = pd.read_csv(config.DROPPED_DAYS, index_col=0, parse_dates=True)


def section(title):
    print(f"\n=== {title} ===")


section("1. Coverage")
print(f"{data.index[0].date()} to {data.index[-1].date()}, {len(data):,} days")
print(f"Dates sorted: {data.index.is_monotonic_increasing} | duplicate dates: {data.index.duplicated().sum()} "
      f"| missing values: {int(data.isna().sum().sum())}")
per_year = data.groupby(data.index.year).size().iloc[1:-1]      # full years only
print(f"Days per full year: min {per_year.min()} ({per_year.idxmin()}), max {per_year.max()} ({per_year.idxmax()})")
gaps = data.index.to_series().diff().dt.days
print("Five longest gaps (calendar days, ending on):")
for d, g in gaps.nlargest(5).items():
    print(f"  {d.date()}  {int(g)} days")

section("2. Levels")
for col in ["DEXJPUS", "DGS2", "VIXCLS"]:
    s = data[col]
    print(f"{col:8s} min {s.min():7.2f} on {s.idxmin().date()}   max {s.max():7.2f} on {s.idxmax().date()}")

section("3. Daily returns r (%)")
r = data["r"]
print(f"mean {r.mean():.4f}   SD {r.std():.4f}   annualised volatility {r.std() * np.sqrt(252):.1f}%")
print("Ten largest moves:")
for d in r.abs().nlargest(10).index:
    print(f"  {d.date()}  {r[d]:+.3f}")

section("4. Regressors (row date = day after the move)")
for col, unit in [("dy2", "bp"), ("dvix", "VIX points")]:
    s = data[col]
    top = ", ".join(f"{d.date()} ({s[d]:+.1f})" for d in s.abs().nlargest(3).index)
    print(f"{col:4s} SD {s.std():.2f} {unit}; three largest: {top}")

section("5. Dropped days")
pattern = dropped.isna().apply(lambda row: " + ".join(row.index[row]), axis=1)
print(f"{len(dropped)} days dropped. Series missing on those days:")
for p, n in pattern.value_counts().items():
    print(f"  {n:4d}  {p}")
year = data.index[-1].year - 1
print(f"Dropped days in {year}:")
print("  " + ", ".join(d.strftime("%a %d %b") for d in dropped.index[dropped.index.year == year]))

section("6. Three random days to compare with the FRED website")
print(data[["DEXJPUS", "DGS2", "VIXCLS"]].sample(3, random_state=1).sort_index().to_string())
