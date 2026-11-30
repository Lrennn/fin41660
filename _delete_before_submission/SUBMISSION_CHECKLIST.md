# Submission checklist

Work on a copy: on GitHub click **Code → Download ZIP**, unzip it, and do the steps below in that copy. The repository keeps everything.

## 1. Remove team-only material

- [ ] Delete the folder `_delete_before_submission/`.
- [ ] In VS Code, search the copy (Ctrl+Shift+F) for `DELETE BEFORE SUBMISSION`. Delete every block it finds, including the marker lines. The search must end with no results.
- [ ] Search for `[fill in]`. Replace every placeholder in `README.md`. The search must end with no results.
- [ ] Search for `raise NotImplementedError`. The search must end with no results.

## 2. Check the contents

Must be in the ZIP:

- [ ] `app.py`, `reproduce.py`, `requirements.txt` with pinned versions, `README.md`
- [ ] `core/` and `.streamlit/`
- [ ] `data/usdjpy_snapshot.csv`, `data/dropped_days.csv`, `data/SOURCE.txt`
- [ ] `outputs/forecasts.csv`, the scoreboards and `outputs/table1.csv`
- [ ] the report PDF (main text at most 20 pages, both signed statements in the appendix)

Must not be in the ZIP:

- [ ] `.venv/`, `__pycache__/`, the video or raw recordings, the Word file, the Excel to-do list

## 3. Final test

- [ ] Unzip the finished ZIP into a new folder.
- [ ] Follow only `README.md`: create a fresh environment, `pip install -r requirements.txt`.
- [ ] `python reproduce.py` prints the same numbers as Tables 2 and 3 of the report.
- [ ] `streamlit run app.py` opens, and changing the horizon and the window updates every table and chart.

## 4. Upload

- [ ] ZIP on Brightspace before Friday 18 December 2026, 23:30.
- [ ] Video (at most 10 minutes, at most 500 MB, every member on camera) on Brightspace and the Google Drive folder.
- [ ] Every member completes the peer-assessment form.
