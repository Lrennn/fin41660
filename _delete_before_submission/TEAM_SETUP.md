# Team setup guide

## 1. Install (once per laptop)

1. **GitHub account** – <https://github.com/signup>; send your username to the group chat, then accept the invitation email for **fin41660-horserace**.
2. **Python 3.14** – everyone uses 3.14, not 3.15 (statsmodels has no 3.15 release yet).
   - Windows: <https://www.python.org/downloads/windows/> → newest **Python 3.14.x** → **Windows installer (64-bit)**. Tick **Add python.exe to PATH**, then *Install Now*.
   - Mac: <https://www.python.org/downloads/macos/> → newest **Python 3.14.x** → **macOS 64-bit universal2 installer**. Afterwards open *Applications → Python 3.14* and double-click **Install Certificates.command**.
3. **VS Code** – <https://code.visualstudio.com/>; then *Extensions* → install **Python** (by Microsoft).
4. **Git** – GitHub Desktop (<https://desktop.github.com/>) includes Git. If you use VS Code for Git instead, install Git from <https://git-scm.com/> (Windows) or accept the Command Line Tools prompt (Mac).

## 2. Get the project

1. Clone **fin41660-horserace** (GitHub Desktop: *File → Clone repository*; VS Code: *Git: Clone*) into a normal folder such as `C:\Projects` or `~/Projects` – **not** inside OneDrive, iCloud, Dropbox or Google Drive.
2. Open the folder in VS Code and trust the authors.
3. **Ctrl+Shift+P** (Mac **Cmd+Shift+P**) → *Python: Create Environment* → *Venv* → **Python 3.14** → tick `requirements.txt`.
4. The bottom-right corner of VS Code should show **3.14.x ('.venv')**.
5. Open `_delete_before_submission/check_setup.py` and click **Run** (▶). You should see **ALL CHECKS PASSED**.

## 3. Daily Git routine

| When | GitHub Desktop | VS Code |
|---|---|---|
| Before you start | *Fetch origin* → *Pull origin* | Source Control → ⋯ → *Pull* |
| After a piece of work | Summary → *Commit to main* | Message → *✓ Commit* |
| Straight after | *Push origin* | *Sync Changes* |

Rules: edit only your own files · ask D before adding a package · never commit `.venv`, videos or large files · the repository stays **private** (brief, section 8).

## 4. Who owns which file

| File | Owner |
|---|---|
| `core/config.py`, `core/data.py`, `core/descriptive.py`, `core/models_mean.py` | A |
| `core/models_vol.py`, `core/forecast.py` | B |
| `core/evaluation.py`, `core/plots.py`, `reproduce.py` | C |
| `app.py`, `README.md`, `requirements.txt` | D |

Text between `DELETE BEFORE SUBMISSION` lines says what goes into a file. Read it, write your code, then delete the block.

## 5. Data

The data come straight from FRED; nobody downloads files by hand unless the automatic download fails.

| Step | Command |
|---|---|
| Build the snapshot from FRED | `python -m core.data` |
| Check the lags on three rows | `python -c "from core.data import load_data; print(load_data().iloc[1000:1003].round(4))"` |
| Table 1 | `python -m core.descriptive` |

On the third printed row, `dy2` must equal 100 × (DGS2 on row 2 − DGS2 on row 1) and `dvix` must equal VIXCLS on row 2 − VIXCLS on row 1.

**If the automatic download fails:** open each page below, click **Max** above the chart so the full history is shown, then **Download → CSV (data)**. Save the file in `data/raw/` with exactly the name in the table, and run `python -m core.data --local`. The command stops with a message if a file does not cover 2000-01-01 to 2026-11-20.

| Page | Save as |
|---|---|
| <https://fred.stlouisfed.org/series/DEXJPUS> | `data/raw/DEXJPUS.csv` |
| <https://fred.stlouisfed.org/series/DGS2> | `data/raw/DGS2.csv` |
| <https://fred.stlouisfed.org/series/VIXCLS> | `data/raw/VIXCLS.csv` |

Commit `data/usdjpy_snapshot.csv`, `data/dropped_days.csv` and `data/SOURCE.txt`. Everyone else only pulls; they never rebuild the snapshot.

## 6. Other commands

| Command | What it does |
|---|---|
| `streamlit run app.py` | Opens the dashboard (stop with Ctrl+C) |
| `python reproduce.py` | Rebuilds every number; stops at the first part not written yet |
| `python _delete_before_submission/make_mock_forecasts.py` | Recreates the example forecast table |

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| `check_setup.py` says the environment is not Python 3.14 | Delete `.venv`, restart VS Code, redo step 2.3 and choose 3.14 |
| `CERTIFICATE_VERIFY_FAILED` (Mac) | Run *Install Certificates.command* in *Applications → Python 3.14* |
| Download fails for another reason | Open the FRED link in a browser; if it works there, use the manual download in section 5 |
| `(.venv)` missing in a new terminal (Windows) | Run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`, answer Y, open a new terminal |
| `streamlit` is not recognised | Open a new terminal so `(.venv)` appears |
| Push rejected | Pull first, then push |
