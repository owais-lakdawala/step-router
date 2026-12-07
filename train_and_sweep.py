"""Train the router on traces and print the cost / success trade-off.

    python train_and_sweep.py data/traces.csv
"""
import argparse

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from router.features import build_pipeline, split_by_task
from router.simulate import sweep


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("traces")
    cli.add_argument("--C", type=float, default=1.0)
    cli.add_argument("--large-cost", type=float, default=12.0, help="price of a large-model step relative to a small one")
    cli.add_argument("--save", help="write the fitted pipeline here")
    opt = cli.parse_args()

    df = pd.read_csv(opt.traces)
    train, test = split_by_task(df)
    pipe = build_pipeline(opt.C).fit(train, train["small_ok"])
    p = pipe.predict_proba(test)[:, 1]
    print(f"train steps {len(train)}, test steps {len(test)}, AUC {roc_auc_score(test['small_ok'], p):.3f}\n")

    table = sweep(test, p, np.round(np.arange(0.3, 0.96, 0.05), 2), cost_large=opt.large_cost)
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    if opt.save:
        joblib.dump(pipe, opt.save)


if __name__ == "__main__":
    main()
