"""Replay a routing threshold over held-out traces.

Every row is one agent step that was run on BOTH models, so we know
whether the small model would have succeeded (small_ok) and the large one
(large_ok). A task succeeds only if every step succeeds on whichever model
the router picked.
"""
import numpy as np
import pandas as pd


def evaluate(df: pd.DataFrame, p_small_ok: np.ndarray, threshold: float,
             cost_small=1.0, cost_large=12.0) -> dict:
    use_small = p_small_ok >= threshold
    ok = np.where(use_small, df["small_ok"].to_numpy(), df["large_ok"].to_numpy())
    cost = np.where(use_small, cost_small, cost_large)
    per_task = pd.DataFrame({"task": df["task_id"].to_numpy(), "ok": ok, "cost": cost}).groupby("task")
    return {
        "threshold": threshold,
        "small_share": float(use_small.mean()),
        "task_success": float(per_task["ok"].all().mean()),
        "cost_per_task": float(per_task["cost"].sum().mean()),
    }


def sweep(df, p, thresholds, **kw):
    rows = [evaluate(df, p, t, **kw) for t in thresholds]
    # reference points: everything on one model
    rows.append({**evaluate(df, np.ones(len(df)), 0.5, **kw), "threshold": "all-small"})
    rows.append({**evaluate(df, np.zeros(len(df)), 0.5, **kw), "threshold": "all-large"})
    return pd.DataFrame(rows)
