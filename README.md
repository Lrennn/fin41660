# FIN41660 Group Project – USD/JPY

OLS, ARIMA and GARCH compete with naive benchmarks to forecast daily USD/JPY returns and volatility out of sample.
Role D turns this page into the final README with run instructions before submission .

## Project map

| File | Owner | What it does |
|---|---|---|
| `core/config.py` | A (+ B for forecast design) | Shared settings: dates, 75/25 split, model names |
| `core/data.py` | A | Download FRED data, clean, build `r`, `dy2`, `dvix`; `load_data()` |
| `core/models_mean.py` | A | OLS, ARIMA, zero and historical-mean benchmarks |
| `core/models_vol.py` | B | GARCH, rolling-variance and EWMA benchmarks |
| `core/forecast.py` | B | Rolling forecast loop → `outputs/forecasts.csv` |
| `core/evaluation.py` | C | RMSE, MAE, QLIKE, loss ratios, Diebold-Mariano, `scoreboard()` |
| `core/plots.py` | C | Plotly figures for the app and the report |
| `reproduce.py` | C | Rebuilds every number; also shows which parts are not written yet |
| `app.py` | D | Streamlit dashboard |
| `tests/mock_forecasts.csv` | C | Fake forecast table so C and D can start before real forecasts exist |
| `data/`, `outputs/`, `notebooks/` | – | Data snapshot, results written by code, drafts |

Each file starts with a note naming its owner and tasks. Functions still to write stop with a message such as
`Role C, task E7, core/evaluation.py: scoreboard()`. The task IDs match the Excel to-do list and the Task Guide.

**Interface rules (agreed by everyone):**
1. Row t of the data table holds only information known at the forecast origin t (regressors already lagged).
2. `forecast.py` writes one table with six columns: `origin, target, h, model, forecast, actual`. Everything else reads only this table.

---

## Setup (do steps 1–3 before the kick-off meeting)

### Step 1 – GitHub account
Create a free account at <https://github.com/signup> and send your **username** to the group chat.

### Step 2 – Install three programs
**a) Python 3.13** – <https://www.python.org/downloads/>, newest **3.13.x** installer.
- **Windows:** on the first installer screen tick **"Add python.exe to PATH"**.
- **Mac:** afterwards open *Applications → Python 3.13* and double-click **"Install Certificates.command"**.

**b) VS Code** – <https://code.visualstudio.com/>. Then *Extensions* (four squares, left) → search **Python** → install the one by **Microsoft**.

**c) GitHub Desktop** – <https://desktop.github.com/>, then sign in with your GitHub account.

### Step 3 – Accept the invitation
Open the email from GitHub inviting you to **fin41660-horserace** and click **Accept invitation**.

### Step 4 – Download the project
GitHub Desktop → *File → Clone repository* → **fin41660-horserace**.
Choose a normal folder such as `C:\Projects` (Windows) or `~/Projects` (Mac).
**Never** inside OneDrive, iCloud Drive, Dropbox or Google Drive.

### Step 5 – Open it in VS Code
GitHub Desktop → *Repository → Open in Visual Studio Code*. If asked *"Do you trust the authors?"*, click **Yes**.

### Step 6 – Create the environment (installs all packages)
**Ctrl+Shift+P** (Mac: **Cmd+Shift+P**) → **Python: Create Environment** → **Venv** → **Python 3.13** → tick **requirements.txt** → OK. Wait a few minutes.

### Step 7 – Check everything works
Open `check_setup.py` and click **Run** (▶, top right). You should see **ALL CHECKS PASSED**.

---

## Running the project

Open a terminal in VS Code: *Terminal → New Terminal*. The `(.venv)` at the start of the line means the environment is active.

| Command | What happens |
|---|---|
| `streamlit run app.py` | Opens the dashboard in your browser. Stop with **Ctrl+C** in the terminal. |
| `python reproduce.py` | Rebuilds all numbers. Until the project is finished it lists the parts still to write. |
| `python tests/make_mock_forecasts.py` | Recreates the mock forecast table. |

---

## Daily workflow – three buttons in GitHub Desktop

| When | Click |
|---|---|
| Before you start | **Fetch origin**, then **Pull origin** |
| After a piece of work | Write a short summary (bottom left) → **Commit to main** |
| Straight after | **Push origin** |

**Rules**
- Edit **only your own files** (see the project map).
- Need a new package? Ask Role D, who looks after `requirements.txt`.
- Never upload the video, the `.venv` folder or large data files.
- This repository is **private**. Never share code or results with other groups (brief, section 8).
- Log AI use (prompts, and every AI mistake) in the shared AI-use log as you go.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `CERTIFICATE_VERIFY_FAILED` (Mac) | Step 2a: run *Install Certificates.command* |
| VS Code cannot find Python | Restart VS Code. Windows: reinstall Python with *Add python.exe to PATH* ticked |
| "not running inside .venv" | Click the Python version in VS Code's bottom-right corner → choose the one marked **('.venv')** |
| `streamlit` is not recognised | Open a **new** terminal so `(.venv)` appears, then try again |
| A package is missing | Redo Step 6 with **requirements.txt** ticked |
| *Push* is rejected | Click *Pull origin* first, then *Push origin* |
