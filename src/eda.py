"""Exploratory summary of data/calls.csv. Usage: python src/eda.py"""
import pandas as pd

df = pd.read_csv("data/calls.csv", parse_dates=["date"])
served = df[df["abandoned"] == 0]
# load: callers already waiting per estimated active agent
df["load"] = df["queue_len"] / df["active_agents"].clip(lower=1)

print(f"Calls: {len(df)}  Days: {df['date'].nunique()}")
print(f"Abandoned: {df['abandoned'].mean():.1%}")
print(f"No active agent estimated: {(df['active_agents'] == 0).mean():.1%}")
print("\nWait of served calls (seconds):")
print(served["wait"].quantile([0.5, 0.9, 0.99, 1.0]).round(0).to_string())
print("\nQuantiles of queue_len, active_agents, load:")
print(df[["queue_len", "active_agents", "load"]].quantile([0.5, 0.75, 0.9, 0.99]).round(2).to_string())
print("\nBy month:")
month = df.groupby(df["date"].dt.month)
print(pd.DataFrame({
    "calls": month.size(),
    "abandon_%": (100 * month["abandoned"].mean()).round(1),
    "median_wait": month["wait"].median(),
    "load_p90": month["load"].quantile(0.9).round(2),
}).to_string())
print("\nBy type:")
print(df["type"].value_counts().to_string())
