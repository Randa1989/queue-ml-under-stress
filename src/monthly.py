"""Exploratory: test each month Apr-Dec, training on all earlier months (normal load).
Usage: python src/monthly.py"""
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from clean import load, clean

FEATURES = ["hour", "weekday", "priority", "type_code", "queue_len",
            "busy_agents", "active_agents", "arrivals_30m", "last_wait"]


def erlang_a(queue_len, agents, mu, theta):
    return np.array([np.sum(1.0 / (n * mu + np.arange(1, q + 2) * theta))
                     for q, n in zip(queue_len.astype(int), agents.clip(lower=1))])


def fit(x, y):
    model = XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.05,
                         subsample=0.8, colsample_bytree=0.8, random_state=42)
    return model.fit(x, y)


df = pd.read_csv("data/calls.csv", parse_dates=["date"])
df = df[df["type"] != "TT"].copy()
df["type_code"] = df["type"].astype("category").cat.codes
df["load"] = df["queue_len"] / df["active_agents"].clip(lower=1)
raw = clean(load("data/raw"))
raw = raw[(raw["outcome"] == "AGENT") & (raw["type"] != "TT")]

rows = []
for m in range(4, 13):
    print(f"testing month {m} ...", flush=True)
    past = df["date"].dt.month < m
    t75, t90 = df.loc[past, "load"].quantile([0.75, 0.90])
    normal = past & (df["load"] <= t75)
    service = raw[raw["date"].dt.month < m]
    mu = 1.0 / (service["ser_exit"] - service["ser_start"]).mean()
    theta = df.loc[normal, "abandoned"].sum() / df.loc[normal, "wait"].sum()

    d = df.copy()
    d["erlang"] = erlang_a(d["queue_len"], d["active_agents"], mu, theta)
    tr = d[normal & (d["abandoned"] == 0)]
    te = d[(d["date"].dt.month == m) & (d["abandoned"] == 0) & (d["load"] > t90)]
    x = FEATURES + ["erlang"]
    xgb = np.clip(fit(tr[FEATURES], tr["wait"]).predict(te[FEATURES]), 0, None)
    resid = np.clip(te["erlang"] + fit(tr[x], tr["wait"] - tr["erlang"]).predict(te[x]), 0, None)

    diff = np.abs(resid - te["wait"]) - np.abs(xgb - te["wait"])
    day = diff.groupby(te["date"]).agg(["sum", "count"]).to_numpy()
    pick = np.random.default_rng(42).integers(0, len(day), (2000, len(day)))
    low, high = np.percentile(day[pick, 0].sum(1) / day[pick, 1].sum(1), [2.5, 97.5])
    rows.append({"month": m, "n": len(te), "days": len(day),
                 "xgb_MAE": np.abs(xgb - te["wait"]).mean(),
                 "resid_MAE": np.abs(resid - te["wait"]).mean(),
                 "diff": diff.mean(), "low": low, "high": high,
                 "xgb_bias": (xgb - te["wait"]).mean(),
                 "resid_bias": (resid - te["wait"]).mean()})

res = pd.DataFrame(rows).round(1)
res.to_csv("data/monthly.csv", index=False)
print("\nvery_high load, seconds (diff < 0 = hybrid better)")
print(res.to_string(index=False))
