import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["step_idx", "prompt_tokens", "n_tools_available", "prev_failures"]
CATEGORICAL = ["tool"]
TEXT = "instruction"


def build_pipeline(C: float = 1.0) -> Pipeline:
    pre = ColumnTransformer([
        ("txt", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), TEXT),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("num", StandardScaler(), NUMERIC),
    ])
    clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
    return Pipeline([("pre", pre), ("clf", clf)])


def split_by_task(df: pd.DataFrame, test_frac=0.25, seed=0):
    """Split on task id, not on rows: steps of one task must not leak
    between train and test."""
    rng = np.random.default_rng(seed)
    tasks = rng.permutation(np.asarray(df["task_id"].unique(), dtype=object))
    test = set(tasks[: int(len(tasks) * test_frac)])
    mask = df["task_id"].isin(test)
    return df[~mask], df[mask]
