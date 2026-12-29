# Do we need complex hybrids to predict waiting times under unseen load?

Waiting-time prediction in a call center when models are trained on normal load only and tested on heavier load.

**Status:** work in progress. Results are preliminary.

## Summary
Models were trained on normal load and tested on heavier load.

- At **normal load**, XGBoost was more accurate than the linear models.
- At **very high load**, linear regression without Erlang-A had lower error than XGBoost in all three time splits.
- Adding the **Erlang-A** estimate to the linear models changed the error by about 1 second or less.
- An XGBoost + Erlang-A hybrid improved on XGBoost in one period, but never clearly beat the best linear model.

## Data
"Anonymous Bank" call-center data, Israel, 1999 (I. Guedj and A. Mandelbaum, Technion SEE Laboratory): https://seelab.net.technion.ac.il/data/

444,448 records, 3,951 dropped in cleaning, 259,852 queued calls over 360 days, 24.6% abandoned. Raw data is not redistributed here.

## Method
- **Load** = callers waiting / estimated active agents.
- **Base split:** train Jan-Sep on load <= 75th percentile (0.57); test Oct-Dec. "High" is 0.57-0.90, "very high" is above 0.90.
- Callback calls (type TT) are excluded. Models are evaluated on served calls only.
- **Hybrid-feature:** XGBoost with the Erlang-A estimate as a feature.
- **Hybrid-residual:** Erlang-A estimate plus XGBoost prediction of its error.

## Base results (MAE, seconds)
| Model | Normal (n=41,649) | High (n=4,406) | Very high (n=1,950) |
|---|---|---|---|
| Erlang-A | 54.5 | 103.7 | 150.2 |
| Last observed wait | 73.2 | 118.3 | 150.9 |
| XGBoost | 51.5 | 88.4 | 151.0 |
| Hybrid-feature | 51.6 | 89.5 | 137.8 |
| Hybrid-residual | 51.5 | 95.8 | 113.1 |
| XGBoost, trained on all loads | 51.5 | 85.1 | 114.1 |

## Robustness at very high load
Difference in MAE, Hybrid-residual minus XGBoost (negative means the hybrid is better), with 95% intervals from resampling days.

| Setting | Difference | 95% interval |
|---|---|---|
| Train 1-9, test 10-12 (base) | -37.9 | -49.8 to -23.4 |
| Train 1-3, test 4-6 | -15.6 | -33.0 to 4.5 |
| Train 1-6, test 7-9 | +1.0 | -5.9 to 8.6 |

Changing the load thresholds or the random seed on the base split kept the gain (-21 to -37 seconds). These runs share the same test period, so they do not show that the gain repeats over time.

## Month by month (exploratory)
Each month was tested after training on all earlier months. The hybrid was clearly better in April (-30.5), November (-45.6) and December (-38.5), the months where XGBoost underestimated waits by more than 100 seconds. The other months (May-October) showed no clear difference; September and October have very few very-high-load calls.

This pattern was noticed after seeing the results. It is a hypothesis, not a deployment rule.

## Linear models versus XGBoost at very high load
Linear regression with all features, **without** Erlang-A (MAE, seconds).

| Split | Linear | XGBoost | Difference | 95% interval |
|---|---|---|---|---|
| Train 1-9, test 10-12 | 112.8 | 151.0 | -38.2 | -47.0 to -27.5 |
| Train 1-3, test 4-6 | 118.0 | 137.1 | -19.2 | -35.0 to -1.6 |
| Train 1-6, test 7-9 | 103.9 | 112.3 | -8.4 | -14.3 to -1.8 |

With queue-state features only, the differences were -37.4, -17.7 and -5.1; the last interval includes zero.

At high (intermediate) load the comparison was mixed: the linear model was better in one split, similar in one and worse in one.

The linear and ablation analyses were added after seeing the hybrid results, and reuse the same test periods.

## Limitations
- One small call center, data from 1999.
- Agent numbers are estimated from who served in the last 30 minutes.
- Abandoned callers are not included in the error measures, which may bias results.
- Erlang-A ignores priorities and skills.
- Linear inputs already describe the queue state (queue length, agents, last wait), so these results do not say queueing information is useless.

## Run
    pip install -r requirements.txt
    python src/clean.py data/raw data/calls.csv
    python src/eda.py
    python src/train.py
    python src/robust.py
    python src/monthly.py
    python src/linear.py
    python src/ablation.py

Put the monthly data files in `data/raw/` first. Saved outputs are in `results/`.
