import numpy as np
import pandas as pd

from router.simulate import evaluate


def _df():
    return pd.DataFrame({
        "task_id": ["a", "a", "b"],
        "small_ok": [1, 0, 1],
        "large_ok": [1, 1, 1],
    })


def test_all_large_succeeds_and_costs_most():
    r = evaluate(_df(), np.zeros(3), 0.5, cost_small=1, cost_large=10)
    assert r["task_success"] == 1.0
    assert r["cost_per_task"] == 15.0  # (20 + 10) / 2


def test_one_bad_small_step_fails_the_task():
    r = evaluate(_df(), np.ones(3), 0.5)
    assert r["task_success"] == 0.5


def test_routing_the_hard_step_up():
    r = evaluate(_df(), np.array([0.9, 0.2, 0.9]), 0.5, cost_small=1, cost_large=10)
    assert r["task_success"] == 1.0
    assert r["small_share"] == 2 / 3
