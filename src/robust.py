"""Robustness checks, all settings fixed in advance. Usage: python src/robust.py"""
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from clean import load, clean

FEATURES = ["hour", "weekday", "priority", "type_code", "queue_len",
            "busy_agents", "active_agents", "arrivals_30m", "last_wait"]
# name: (last training month, last test month, low quantile, high quantile, seed)
SETTINGS = {
    "base": (9, 12, .75, .90, 42),
    "train1-3": (3, 6, .75, .90, 42),
    "train1-6": (6, 9, .75, .90, 42),
    "q60-80": (9, 12, .60, .80, 42),
    "q85-95": (9, 12, .85, .95, 42),
    "seed1": (9, 12, .75, .90, 1),
    "seed2": (9, 12, .75, .90, 2),
}


def erlang_a(queue_len, agents, mu, theta):
    return np.array([np.sum(1.0 / (n * mu + np.arange(1, q + 2) * theta))
                     for q, n in zip(queue_len.astype(int), agents.clip(lower=1))])


def fit(x, y, seed):
    model = XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.05,
                         subsample=0.8, colsample_bytree=0.8, random_state=seed)
    return model.fit(x, y)


df = pd.read_csv("data/calls.csv", parse_dates=["date"])
df = df[df["type"] != "TT"].copy()
df["type_code"] = df["type"].astype("category").cat.codes
df["load"] = df["queue_len"] / df["active_agents"].clip(lower=1)
raw = clean(load("data/raw"))
raw = raw[(raw["outcome"] == "AGENT") & (raw["type"] != "TT")]

rows = []
for name, (train_end, test_end, q1, q2, seed) in SETTINGS.items():
    print(f"running {name} ...", flush=True)
    month = df["date"].dt.month
    past, future = month <= train_end, (month > train_end) & (month <= test_end)
    t1, t2 = df.loc[past, "load"].quantile([q1, q2])
    normal = past & (df["load"] <= t1)
    service = raw[raw["date"].dt.month <= train_end]
    mu = 1.0 / (service["ser_exit"] - service["ser_start"]).mean()
    theta = df.loc[normal, "abandoned"].sum() / df.loc[normal, "wait"].sum()

    d = df.copy()
    d["erlang"] = erlang_a(d["queue_len"], d["active_agents"], mu, theta)
    tr = d[normal & (d["abandoned"] == 0)]
    te = d[future & (d["abandoned"] == 0)].copy()
    hybrid = FEATURES + ["erlang"]
    preds = {
        "erlang": te["erlang"],
        "xgb": fit(tr[FEATURES], tr["wait"], seed).predict(te[FEATURES]),
        "h_feat": fit(tr[hybrid], tr["wait"], seed).predict(te[hybrid]),
        "h_resid": te["erlang"] + fit(tr[hybrid], tr["wait"] - tr["erlang"], seed).predict(te[hybrid]),
    }
    err = pd.DataFrame({k: np.abs(np.clip(v, 0, None) - te["wait"]) for k, v in preds.items()},
                       index=te.index)
    bands = {"normal": te["load"] <= t1,
             "high": (te["load"] > t1) & (te["load"] <= t2),
             "very_high": te["load"] > t2}
    rng = np.random.default_rng(42)
    for band, mask in bands.items():
        diff = (err["h_resid"] - err["xgb"])[mask]
        day = diff.groupby(te.loc[mask, "date"]).agg(["sum", "count"]).to_numpy()
        pick = rng.integers(0, len(day), (2000, len(day)))
        boot = day[pick, 0].sum(1) / day[pick, 1].sum(1)
        low, high = np.percentile(boot, [2.5, 97.5])
        rows.append({"setting": name, "band": band, "n": int(mask.sum()),
                     **err[mask].mean().round(1).to_dict(),
                     "resid-xgb": round(diff.mean(), 1), "low": round(low, 1), "high": round(high, 1)})

res = pd.DataFrame(rows)
res.to_csv("data/robustness.csv", index=False)
for band in ["very_high", "high", "normal"]:
    print(f"\n== {band} (MAE, seconds)")
    print(res[res["band"] == band].drop(columns="band").to_string(index=False))
