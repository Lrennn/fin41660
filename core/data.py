"""Download, clean and prepare the FRED data.

Build the snapshot from the FRED website:          python -m core.data
Build it from CSV files saved in data/raw/:        python -m core.data --local

Timing: DEXJPUS is the New York noon rate, while DGS2 and VIXCLS are closing values.
At the forecast origin t (noon on day t) only the closing values of day t-1 are known,
so both regressors enter with a one-day lag. Row t therefore holds only information
available at the origin.

Columns of the prepared table:
    DEXJPUS   yen per US dollar
    DGS2      US 2-year Treasury yield (%)
    VIXCLS    VIX
    r         100 * log(DEXJPUS_t / DEXJPUS_{t-1}); positive means the yen weakened
    dy2       100 * (DGS2_{t-1} - DGS2_{t-2}), in basis points
    dvix      VIXCLS_{t-1} - VIXCLS_{t-2}
"""

import io
import sys
import urllib.request
from datetime import date

import numpy as np
import pandas as pd

from core import config

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"


def parse_fred_csv(source, series_id):
    """Parse a FRED CSV (file path or file-like object) into a float Series named `series_id`."""
    df = pd.read_csv(source, index_col=0, parse_dates=True, na_values=".")
    return pd.to_numeric(df.iloc[:, 0], errors="coerce").rename(series_id)


def download_fred(series_id, timeout=60):
    """Download one series from the FRED website."""
    req = urllib.request.Request(FRED_URL.format(series_id), headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        text = resp.read().decode("utf-8")
    return parse_fred_csv(io.StringIO(text), series_id)


def read_local(series_id):
    """Read one series from data/raw/<series_id>.csv, as saved from the FRED website."""
    path = config.RAW_DIR / f"{series_id}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Save the CSV from https://fred.stlouisfed.org/series/{series_id}")
    return parse_fred_csv(path, series_id)


def get_raw(local=False):
    """All series in config.SERIES, restricted to config.START..config.END."""
    fetch = read_local if local else download_fred
    series = [fetch(s) for s in config.SERIES]
    start, end = pd.Timestamp(config.START), pd.Timestamp(config.END)
    for s in series:
        first, last = s.first_valid_index(), s.last_valid_index()
        if first > start + pd.Timedelta(days=7) or last < end:
            raise ValueError(f"{s.name} covers {first.date()} to {last.date()}, "
                             f"but the sample needs {config.START} to {config.END}.")
    raw = pd.concat(series, axis=1)
    raw.index.name = "date"
    return raw.loc[config.START:config.END]


def prepare(raw):
    """Keep common trading days and add r, dy2 and dvix.

    Days on which any series is missing are dropped rather than forward-filled,
    because forward-filling creates artificial zero changes and understates volatility.
    Returns the prepared table and the dropped days.
    """
    dropped = raw[raw.isna().any(axis=1)]
    data = raw.dropna().copy()
    data["r"] = 100 * np.log(data["DEXJPUS"]).diff()
    data["dy2"] = 100 * data["DGS2"].diff().shift(1)
    data["dvix"] = data["VIXCLS"].diff().shift(1)
    return data.dropna(), dropped


def write_source_note(n_raw, n_dropped, data, local):
    """Record the data sources, retrieval method and date, and the sample in data/SOURCE.txt."""
    method = "CSV files downloaded from the FRED website (data/raw/)" if local else "FRED CSV endpoint " + FRED_URL
    lines = [
        "DEXJPUS  Japanese Yen to U.S. Dollar Spot Exchange Rate (noon buying rate, New York)",
        "         https://fred.stlouisfed.org/series/DEXJPUS",
        "DGS2     Market Yield on U.S. Treasury Securities at 2-Year Constant Maturity",
        "         https://fred.stlouisfed.org/series/DGS2",
        "VIXCLS   CBOE Volatility Index: VIX",
        "         https://fred.stlouisfed.org/series/VIXCLS",
        "",
        f"Retrieved via:    {method}",
        f"Snapshot date:    {date.today().isoformat()}",
        f"Requested range:  {config.START} to {config.END}",
        f"Days retrieved:   {n_raw}",
        f"Days dropped:     {n_dropped} (at least one series missing; see dropped_days.csv)",
        f"Final sample:     {data.index[0].date()} to {data.index[-1].date()}, {len(data)} days",
    ]
    config.SOURCE_NOTE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_snapshot(local=False):
    """Retrieve and prepare the data, save the snapshot and return the prepared table."""
    raw = get_raw(local)
    data, dropped = prepare(raw)
    config.SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    dropped.to_csv(config.DROPPED_DAYS)
    data.to_csv(config.SNAPSHOT)
    write_source_note(len(raw), len(dropped), data, local)
    n_est = config.n_estimation(len(data))
    print(f"Retrieved {len(raw):,} days; dropped {len(dropped):,} with a missing series.")
    print(f"Saved {len(data):,} days ({data.index[0].date()} to {data.index[-1].date()}) to {config.SNAPSHOT.name}.")
    print(f"Estimation window: {n_est:,} days; evaluation window: {len(data) - n_est:,} days.")
    return data


def load_data():
    """Return the prepared table from the snapshot."""
    if not config.SNAPSHOT.exists():
        raise FileNotFoundError(f"{config.SNAPSHOT} not found. Run `python -m core.data` to build it.")
    return pd.read_csv(config.SNAPSHOT, index_col=0, parse_dates=True)


if __name__ == "__main__":
    build_snapshot(local="--local" in sys.argv)
