"""
data.py - download, clean and prepare the data.

Owner: Role A.  Task Guide: D1, D2, D3, D4 (and D6 for descriptive statistics).

Row-t rule: row t holds only information known at the forecast origin t
(New York noon on day t). Yields and VIX are closing values, so they enter with a one-day lag.

Columns returned by load_data():
    DEXJPUS   yen per US dollar (level)
    DGS2      US 2-year Treasury yield in % (level)
    VIXCLS    VIX (level)
    r         100 * log(DEXJPUS_t / DEXJPUS_{t-1}); positive = yen weakened
    dy2       100 * (DGS2_{t-1} - DGS2_{t-2}), in basis points   -> known at origin t
    dvix      VIXCLS_{t-1} - VIXCLS_{t-2}                         -> known at origin t
"""

import pandas as pd

from core import config


def download_fred(series_id):
    """Download one FRED series as a pandas Series named `series_id`.

    TODO (task D1): copy the download code from check_setup.py (urllib with a User-Agent header,
    then pd.read_csv with na_values=".").
    """
    raise NotImplementedError("Role A, task D1, core/data.py: download_fred()")


def download_all():
    """Download config.SERIES and return one DataFrame from config.START to config.END.

    TODO (task D1).
    """
    raise NotImplementedError("Role A, task D1, core/data.py: download_all()")


def build_snapshot():
    """Run the full data pipeline once and save it.

    TODO (tasks D2-D4):
      1. raw = download_all()
      2. save days with any missing value to config.DROPPED_DAYS, then drop them (no forward fill)
      3. add columns r, dy2, dvix exactly as described at the top of this file, then dropna()
      4. save to config.SNAPSHOT and write data/SOURCE.txt (series, links, download date)
    Returns the final DataFrame.
    """
    raise NotImplementedError("Role A, tasks D2-D4, core/data.py: build_snapshot()")


def load_data(download=False):
    """Return the prepared table. Reads the dated snapshot, so everyone gets identical numbers.

    download=True rebuilds the snapshot from FRED first (only Role A should need this).
    """
    if download:
        build_snapshot()
    if not config.SNAPSHOT.exists():
        raise NotImplementedError(
            "Role A, tasks D1-D4: no data snapshot yet (data/usdjpy_snapshot.csv). "
            "It appears once build_snapshot() is written and run."
        )
    return pd.read_csv(config.SNAPSHOT, index_col=0, parse_dates=True)
