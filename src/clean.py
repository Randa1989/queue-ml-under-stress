"""Clean Anonymous Bank monthly files and build features known at queue entry.

Usage: python src/clean.py data/raw data/calls.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

WINDOW = 30 * 60  # seconds of history used for rates and staffing
TIMES = ["vru_entry", "q_start", "q_exit", "ser_start", "ser_exit"]


def seconds(col):
    return pd.to_timedelta(col, errors="coerce").dt.total_seconds()


def load(folder):
    files = sorted(Path(folder).glob("*.txt"))
    if not files:
        sys.exit(f"No .txt files in {folder}")
    df = pd.concat((pd.read_csv(f, sep=r"\s+", dtype=str) for f in files), ignore_index=True)
    df.columns = df.columns.str.lower()
    for c in TIMES:
        df[c] = seconds(df[c])
    df["date"] = pd.to_datetime(df["date"], format="%y%m%d", errors="coerce")
    df["outcome"] = df["outcome"].str.upper()
    return df


def clean(df):
    n = len(df)
    df = df[df["outcome"].isin(["AGENT", "HANG"])].dropna(subset=["date", *TIMES])
    df = df[(df["q_exit"] >= df["q_start"]) & (df["ser_exit"] >= df["ser_start"])]
    print(f"Dropped {n - len(df)} of {n} rows")
    return df.reset_index(drop=True)


def day_features(day):
    queued = day[day["q_start"] > 0].sort_values("q_start").copy()
    served = day[(day["outcome"] == "AGENT") & (day["ser_start"] > 0)]
    qs, qe = queued["q_start"].to_numpy(), queued["q_exit"].to_numpy()
    ss, se = served["ser_start"].to_numpy(), served["ser_exit"].to_numpy()
    agents = served["server"].to_numpy()
    served_q = (queued["outcome"] == "AGENT").to_numpy()
    rows = []
    for t in qs:
        recent = (qs >= t - WINDOW) & (qs < t)
        done = served_q & (qe < t)  # waits already finished
        last = qs[done][np.argmax(qe[done])] if done.any() else None
        rows.append({
            "queue_len": int(((qs < t) & (qe > t)).sum()),
            "busy_agents": int(((ss <= t) & (se > t)).sum()),
            "active_agents": len(set(agents[(ss <= t) & (se >= t - WINDOW)])),
            "arrivals_30m": int(recent.sum()),
            "last_wait": float(qe[done].max() - last) if last is not None else np.nan,
        })
    return queued.join(pd.DataFrame(rows, index=queued.index))


def build(df):
    out = pd.concat(day_features(d) for _, d in df.groupby("date"))
    out["hour"] = (out["q_start"] // 3600).astype(int)
    out["weekday"] = out["date"].dt.dayofweek
    out["wait"] = out["q_exit"] - out["q_start"]
    out["abandoned"] = (out["outcome"] == "HANG").astype(int)
    cols = ["date", "q_start", "hour", "weekday", "type", "priority", "queue_len",
            "busy_agents", "active_agents", "arrivals_30m", "last_wait",
            "wait", "abandoned"]
    return out[cols]


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    result = build(clean(load(src)))
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(dst, index=False)
    print(f"Saved {len(result)} queued calls to {dst}")
