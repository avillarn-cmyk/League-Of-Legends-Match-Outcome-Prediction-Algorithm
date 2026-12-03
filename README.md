# League of Legends Match Outcome Predictor

The app supports three estimates:

- **Pre-match:** uses the five picks and five bans for each side.
- **10-minute snapshot:** uses the draft plus team totals derived from player
  stats at 10 minutes.
- **15-minute snapshot:** uses the draft plus team totals derived from player
  stats at 15 minutes.

Draft features come from the 2025 and 2026 team datasets in `Data/`. Snapshot
features come from the matching 2025 and 2026 player datasets. The loader checks
that the combined team and player files have matching match IDs and rejects
duplicate matches across files. Each champion pick and ban is encoded as a
categorical feature. Snapshot models additionally use the Blue-minus-Red
differences for kills, deaths, assists, gold, XP, creep score, and first blood.
The combined files contain 20,010 matches; after filtering, the models use
19,553 complete drafts and about 18,566 complete snapshots at each minute.

**Known limitation:** The datasets identify which side eventually got first
blood but do not include the event timestamp. Snapshot models use first-blood
side as an input, so it may not have been known at the selected 10- or 15-minute
cutoff for every match. This caveat is acknowledged in the report; interpret
the snapshot results accordingly.

The app offers two algorithms for each prediction stage: Logistic Regression
as a linear baseline, and Random Forest to model non-linear relationships and
interactions between draft and snapshot features. Both are evaluated using the
same stratified 80/20 train/test split, and the selected model's held-out
accuracy is shown with each prediction. Random Forest was chosen over KNN
because the draft inputs are high-dimensional categorical indicators, where
distance-based neighbors may be less informative.

Matches without all five picks and all five bans per side are excluded. In-game
models also exclude matches missing any of the player snapshot values. Final
match stats and the match result are never used as input features.

`Data/champions.csv` is not required for these models. It contains base champion
stats, but lacks champion matchup/win-rate data and does not cover every
champion in the team dataset. Champion options are loaded from the picks and
bans in the team dataset instead.

## Run locally

Use Python 3.13 and create a fresh virtual environment from the project root.
The FastAPI and Starlette versions are pinned together because incompatible
versions can prevent the API from starting.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m uvicorn Backend.app:app --reload
```

### macOS or Linux

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python -m uvicorn Backend.app:app --reload
```

All four match datasets must be present in `Data/`:
`chaincc-teams-match-data-2025.csv`, `chaincc-players-match-data-2025.csv`,
`chaincc-teams-match-data-2026.csv`, and
`chaincc-players-match-data-2026.csv`. Open <http://127.0.0.1:8000> after the
server starts. Models train and are cached on the first API request. The app
shows held-out test accuracy for the selected stage. These estimates are based
on the provided match data and are not guaranteed outcomes.

## Run model tests

```powershell
python -m unittest Backend.test_model
```
