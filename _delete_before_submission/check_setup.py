"""
check_setup.py - run this once to check your computer is ready.

How to run: open this file in VS Code and click the Run button (triangle, top right).
You should see "ALL CHECKS PASSED" at the end.
"""

import importlib
import io
import sys
import urllib.request

PACKAGES = ["numpy", "pandas", "scipy", "statsmodels", "arch", "matplotlib", "plotly", "streamlit"]
FRED_SERIES = {
    "DEXJPUS": "USD/JPY exchange rate (yen per dollar)",
    "DGS2": "US 2-year Treasury yield",
    "VIXCLS": "VIX volatility index",
}
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"

problems = []

# ------------------------------------------------------------------ 1. Python
print("1) Python version")
v = sys.version_info
print(f"   You are using Python {v.major}.{v.minor}.{v.micro}")
print(f"   Python location: {sys.executable}")
if ".venv" not in sys.executable:
    print("   WARNING: this is not the project's .venv Python.")
    print("   In VS Code, click the Python version in the bottom-right corner and choose the one marked ('.venv').")
    problems.append("Not running inside the .venv environment")
if (v.major, v.minor) != (3, 14):
    problems.append(f"This environment uses Python {v.major}.{v.minor}; the group uses 3.14 - delete the .venv folder and create it again with Python 3.14")
print()

# ------------------------------------------------------------------ 2. Packages
print("2) Packages")
for name in PACKAGES:
    try:
        mod = importlib.import_module(name)
        print(f"   OK    {name:<12} {getattr(mod, '__version__', '')}")
    except Exception as e:  # noqa: BLE001
        print(f"   FAIL  {name:<12} {type(e).__name__}: {e}")
        problems.append(f"Package '{name}' is missing - redo the 'Python: Create Environment' step and tick requirements.txt")
print()

# ------------------------------------------------------------------ 3. Data download
print("3) Data download from FRED")
try:
    import pandas as pd
except Exception:  # noqa: BLE001
    pd = None
    print("   Skipped: pandas is not installed.")
    problems.append("Cannot test the download without pandas")

if pd is not None:
    for sid, label in FRED_SERIES.items():
        try:
            req = urllib.request.Request(FRED_URL.format(sid), headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                text = resp.read().decode("utf-8")
            df = pd.read_csv(io.StringIO(text), index_col=0, parse_dates=True, na_values=".")
            s = pd.to_numeric(df.iloc[:, 0], errors="coerce").dropna()
            print(f"   OK    {sid:<8} {label}: {len(s):,} days, "
                  f"{s.index[0].date()} to {s.index[-1].date()}, latest = {s.iloc[-1]}")
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            print(f"   FAIL  {sid:<8} {type(e).__name__}: {msg[:150]}")
            if "CERTIFICATE_VERIFY_FAILED" in msg:
                problems.append("Mac certificate problem - open Applications > Python 3.14 and double-click 'Install Certificates.command', then run again")
            else:
                problems.append(f"Could not download {sid} - check your internet connection and try again")
print()

# ------------------------------------------------------------------ summary
print("=" * 60)
if problems:
    print("SOME CHECKS FAILED. Fix these, then run this file again:")
    for i, p in enumerate(dict.fromkeys(problems), 1):
        print(f"  {i}. {p}")
else:
    print("ALL CHECKS PASSED - your computer is ready.")
print("=" * 60)
