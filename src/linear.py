"""Are simple linear models as good as the hybrid? Settings fixed in advance.
Usage: python src/linear.py"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor

from clean import load, clean

FEATURES = ["hour", "weekday", "priority", "type_code", "queue_len",
            "busy_agents", "active_agents", "arrivals_30m", "last_wait"]
SPLITS = {"base": (9, 12), "train1-3": (3, 6), "train1-6": (6, 9)}
LINEAR = {
    "lin_erlang": ["erlang"],
    "lin_queue": ["erlang", "queue_len", "load", "active_agents", "last_wait"],
}


def erlang_a(queue_len, agents, mu, theta):
    return np.array([np.sum(1.0 / (n * mu + np.arange(1, q + 2) * theta))
                     for q, n in zip(queue_len.astype(int), agents.clip(lower=1))])


def fit_xgb(x, y):
    model = XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.05,
                         subsample=0.8, colsample_bytree=0.8, random_state=42)
    return model.fit(x, y)


df = pd.read_csv("data/calls.csv", parse_dates=["date"])
df = df[df["type"] != "TT"].copy()
df["type_code"] = df["type"].astype("category").cat.codes
df["load"] = df["queue_len"] / df["active_agents"].clip(lower=1)
dummies = pd.get_dummies(df[["hour", "weekday", "type_code"]].astype(str), dtype=float)
df = df.join(dummies)
LINEAR["lin_all"] = (LINEAR["lin_queue"] + ["busy_agents", "arrivals_30m", "priority"]
                     + list(dummies.columns))
raw = clean(load("data/raw"))
raw = raw[(raw["outcome"] == "AGENT") & (raw["type"] != "TT")]

rows = []
for name, (train_end, test_end) in SPLITS.items():
    print(f"running {name} ...", flush=True)
    month = df["date"].dt.month
    past, future = month <= train_end, (month > train_end) & (month <= test_end)
    t75, t90 = df.loc[past, "load"].quantile([0.75, 0.90])
    normal = past & (df["load"] <= t75)
    service = raw[raw["date"].dt.month <= train_end]
    mu = 1.0 / (service["ser_exit"] - service["ser_start"]).mean()
    theta = df.loc[normal, "abandoned"].sum() / df.loc[normal, "wait"].sum()

    d = df.copy()
    d["erlang"] = erlang_a(d["queue_len"], d["active_agents"], mu, theta)
    tr = d[normal & (d["abandoned"] == 0)].copy()
    te = d[future & (d["abandoned"] == 0)].copy()
    fill = tr["wait"].mean()
    tr["last_wait_f"], te["last_wait_f"] = tr["last_wait"].fillna(fill), te["last_wait"].fillna(fill)

    x = FEATURES + ["erlang"]
    preds = {
        "xgb": fit_xgb(tr[FEATURES], tr["wait"]).predict(te[FEATURES]),
        "h_resid": te["erlang"] + fit_xgb(tr[x], tr["wait"] - tr["erlang"]).predict(te[x]),
    }
    for model_name, cols in LINEAR.items():
        cols = ["last_wait_f" if c == "last_wait" else c for c in cols]
        preds[model_name] = LinearRegression().fit(tr[cols], tr["wait"]).predict(te[cols])
    err = pd.DataFrame({k: np.abs(np.clip(v, 0, None) - te["wait"]) for k, v in preds.items()},
                       index=te.index)

    bands = {"normal": te["load"] <= t75,
             "high": (te["load"] > t75) & (te["load"] <= t90),
             "very_high": te["load"] > t90}
    rng = np.random.default_rng(42)
    for band, mask in bands.items():
        for model_name in LINEAR:
            diff = (err["h_resid"] - err[model_name])[mask]
            day = diff.groupby(te.loc[mask, "date"]).agg(["sum", "count"]).to_numpy()
            pick = rng.integers(0, len(day), (2000, len(day)))
            low, high = np.percentile(day[pick, 0].sum(1) / day[pick, 1].sum(1), [2.5, 97.5])
            rows.append({"split": name, "band": band, "linear": model_name,
                         "linear_MAE": err.loc[mask, model_name].mean(),
                         "h_resid_MAE": err.loc[mask, "h_resid"].mean(),
                         "xgb_MAE": err.loc[mask, "xgb"].mean(),
                         "diff": diff.mean(), "low": low, "high": high})

res = pd.DataFrame(rows).round(1)
res.to_csv("data/linear.csv", index=False)
for band in ["very_high", "high", "normal"]:
    print(f"\n== {band} (diff = h_resid - linear; negative = hybrid better)")
    print(res[res["band"] == band].drop(columns="band").to_string(index=False))
