# Does queueing theory help machine learning under stress?

Waiting-time prediction in a call center: Erlang-A vs XGBoost vs hybrid,
trained on normal load and tested on unseen peaks.

**Status:** data preparation. No results yet.

## Data
"Anonymous Bank" call-center data, 1999 (I. Guedj and A. Mandelbaum, Technion SEELab).
Download the monthly files from https://seelab.net.technion.ac.il/data/ into `data/raw/`.
The data is not redistributed here. Publications should acknowledge the source
and notify Prof. Mandelbaum.

## Run
    pip install -r requirements.txt
    pytest
    python src/clean.py data/raw data/calls.csv

## Known limitations
- `active_agents` is estimated (agents who served in the last 30 minutes), not a staffing record.
- `wait` of abandoned calls is censored; do not treat it as the wait they would have had.
- `type` and `priority` are kept as raw codes.

## Plan
1. Cleaning and features
2. Exploratory analysis and load definition
3. Erlang-A, XGBoost, hybrid
4. Stress test and paper draft
