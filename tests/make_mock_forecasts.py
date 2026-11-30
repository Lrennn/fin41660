"""
make_mock_forecasts.py - creates tests/mock_forecasts.csv, a FAKE forecast table in the agreed six-column format.

Owner: Role C (task E1). Lets Roles C and D build evaluation code and the app before real forecasts exist.
Run it:  python tests/make_mock_forecasts.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import config  # noqa: E402

rng = np.random.default_rng(0)
dates = pd.bdate_range("2021-06-01", periods=400)
rows = []
for h in config.HORIZONS:
    for i in range(len(dates) - h):
        a = rng.normal(0, 0.6 * np.sqrt(h))          # fake realised return (daily sd about 0.6%)
        for m in config.MEAN_MODELS:
            f = 0.0 if m == "zero" else rng.normal(0, 0.05)
            rows.append({"origin": dates[i], "target": dates[i + h], "h": h, "model": m,
                         "forecast": f, "actual": a})
        for m in config.VOL_MODELS:
            rows.append({"origin": dates[i], "target": dates[i + h], "h": h, "model": m,
                         "forecast": 0.36 * h * rng.uniform(0.7, 1.3), "actual": a ** 2})

out = pd.DataFrame(rows)
out.to_csv(config.MOCK_FORECASTS, index=False)
print(f"Saved {len(out):,} rows to {config.MOCK_FORECASTS}")
