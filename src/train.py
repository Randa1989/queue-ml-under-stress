"""Compare waiting-time predictors under unseen load. Usage: python src/train.py

Train: Jan-Sep, normal load only. Test: Oct-Dec, by load band. Served calls only.
"""
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from clean import load, clean

FEATURES = ["hour", "weekday", "priority", "type_code", "queue_len",
            "busy_agents", "active_agents", "arrivals_30m", "last_wait"]


def erlang_a(queue_len, agents, mu, theta):
    """Expected wait of a served caller who finds queue_len ahead (M/M/n+M)."""
    top = int(queue_len.max()) + 1
    out = np.empty(len(queue_len))
    for i, (q, n) in enumerate(zip(queue_len.astype(int), agents.clip(lower=1))):
        k = np.arange(1, min(q, top) + 2)
        out[i] = np.sum(1.0 / (n * mu + k * theta))
    return out


def fit(x, y):
    model = XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.05,
                         subsample=0.8, colsample_bytree=0.8, random_state=42)
    return model.fit(x, y)


df = pd.read_csv("data/calls.csv", parse_dates=["date"])
df = df[df["type"] != "TT"].copy()
df["type_code"] = df["type"].astype("category").cat.codes
df["load"] = df["queue_len"] / df["active_agents"].clip(lower=1)

past = df["date"].dt.month <= 9
t75, t90 = df.loc[past, "load"].quantile([0.75, 0.90])
normal = past & (df["load"] <= t75)

# Queueing parameters, estimated from the training period only
raw = clean(load("data/raw"))
service = raw[(raw["date"].dt.month <= 9) & (raw["outcome"] == "AGENT") & (raw["type"] != "TT")]
mu = 1.0 / (service["ser_exit"] - service["ser_start"]).mean()
theta = df.loc[normal, "abandoned"].sum() / df.loc[normal, "wait"].sum()
print(f"mu={mu:.5f}/s  theta={theta:.5f}/s  load thresholds: {t75:.2f}, {t90:.2f}")

df["erlang"] = erlang_a(df["queue_len"], df["active_agents"], mu, theta)
served = df["abandoned"] == 0
tr = df[normal & served]
tr_all = df[past & served]
te = df[~past & served].copy()

te["Erlang-A"] = te["erlang"]
te["LastWait"] = te["last_wait"].fillna(tr["wait"].mean())
te["XGB"] = fit(tr[FEATURES], tr["wait"]).predict(te[FEATURES])
hybrid = FEATURES + ["erlang"]
te["Hybrid-feature"] = fit(tr[hybrid], tr["wait"]).predict(te[hybrid])
residual = fit(tr[hybrid], tr["wait"] - tr["erlang"])
te["Hybrid-residual"] = te["erlang"] + residual.predict(te[hybrid])
te["XGB-all-loads"] = fit(tr_all[FEATURES], tr_all["wait"]).predict(te[FEATURES])

models = ["Erlang-A", "LastWait", "XGB", "Hybrid-feature", "Hybrid-residual", "XGB-all-loads"]
bands = {"normal": te["load"] <= t75,
         "high": (te["load"] > t75) & (te["load"] <= t90),
         "very_high": te["load"] > t90}
rows = []
for band, mask in bands.items():
    part = te[mask]
    for m in models:
        err = part[m].clip(lower=0) - part["wait"]
        rows.append({"band": band, "model": m, "n": len(part), "MAE": err.abs().mean(),
                     "RMSE": np.sqrt((err ** 2).mean()), "bias": err.mean()})
res = pd.DataFrame(rows).round(1)
res.to_csv("data/results.csv", index=False)
print(res.to_string(index=False))

# 95% interval of MAE(hybrid) - MAE(XGB), resampling whole days
rng = np.random.default_rng(42)
print("\nMAE difference vs XGB (negative = hybrid better):")
for band, mask in bands.items():
    part = te[mask]
    for m in ["Hybrid-feature", "Hybrid-residual"]:
        diff = ((part[m].clip(lower=0) - part["wait"]).abs()
                - (part["XGB"].clip(lower=0) - part["wait"]).abs())
        day = diff.groupby(part["date"]).agg(["sum", "count"]).to_numpy()
        pick = rng.integers(0, len(day), (2000, len(day)))
        boot = day[pick, 0].sum(1) / day[pick, 1].sum(1)
        low, high = np.percentile(boot, [2.5, 97.5])
        print(f"{band:10s} {m:16s} {diff.mean():7.1f}  [{low:.1f}, {high:.1f}]")
