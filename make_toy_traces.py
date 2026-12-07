"""Generate a toy trace file with the same columns as the real one.

The dissertation traces came from runs against a paid API and can't be
published, so this script makes a synthetic set with a similar structure:
tool-heavy, short steps are easy for the small model; long multi-hop
reasoning steps are not. Good for checking that the code runs, not for
drawing conclusions.

    python make_toy_traces.py --tasks 800 > data/traces.csv
"""
import argparse
import sys

import numpy as np
import pandas as pd

TOOLS = ["search", "calculator", "sql", "http_get", "none"]
EASY = ["look up", "fetch the page", "convert", "list the", "get the price of", "format as json"]
HARD = ["compare and explain", "plan the next steps", "decide which source is right",
        "summarise the conflicting results", "work out why the query failed", "write the final answer"]


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--tasks", type=int, default=800)
    cli.add_argument("--seed", type=int, default=3)
    opt = cli.parse_args()
    rng = np.random.default_rng(opt.seed)

    rows = []
    for t in range(opt.tasks):
        n_steps = rng.integers(2, 8)
        fails = 0
        for i in range(n_steps):
            hard = rng.random() < (0.15 + 0.1 * i)
            phrase = rng.choice(HARD if hard else EASY)
            tool = "none" if hard and rng.random() < 0.6 else rng.choice(TOOLS[:4])
            tokens = int(rng.normal(2400 if hard else 900, 300)) + 150 * i
            p_small = 0.45 if hard else 0.93
            p_small -= 0.00004 * max(tokens - 1500, 0)
            small_ok = rng.random() < p_small
            large_ok = rng.random() < (0.9 if hard else 0.98)
            rows.append({
                "task_id": f"t{t:04d}", "step_idx": i, "tool": tool,
                "instruction": f"{phrase} {rng.choice(['for the user', 'from the results', 'in the table', ''])}".strip(),
                "prompt_tokens": tokens, "n_tools_available": 4, "prev_failures": fails,
                "small_ok": int(small_ok), "large_ok": int(large_ok),
            })
            fails += int(not small_ok)
    pd.DataFrame(rows).to_csv(sys.stdout, index=False)


if __name__ == "__main__":
    main()
