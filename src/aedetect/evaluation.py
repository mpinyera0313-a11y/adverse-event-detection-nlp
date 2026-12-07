"""Grouped splits, grid search on a fixed validation split, the thesis model-selection score, and Monte Carlo
re-splitting of the whole pipeline."""
from __future__ import annotations

import time
from collections.abc import Mapping

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import clone
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, PredefinedSplit, StratifiedShuffleSplit, train_test_split

from .features import FeatureBuilder

SEED = 42


def grouped_split(df: pd.DataFrame, val_size: float = 0.15, test_size: float = 0.15,
                  seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """70/15/15 split at group level, stratified on the label. All rows of a group land in the same split."""
    groups = df[["group", "label"]].drop_duplicates("group")
    train_g, rest_g = train_test_split(groups, test_size=val_size + test_size, random_state=seed,
                                       stratify=groups["label"])
    val_g, test_g = train_test_split(rest_g, test_size=test_size / (val_size + test_size), random_state=seed,
                                     stratify=rest_g["label"])
    pick = lambda g: df[df["group"].isin(set(g["group"]))].reset_index(drop=True)  # noqa: E731
    return pick(train_g), pick(val_g), pick(test_g)


def _stack(a, b):
    return sparse.vstack([a, b]).tocsr() if sparse.issparse(a) else np.vstack([a, b])


def grid_search(grid: Mapping[str, tuple[object, dict]], X_train, y_train, X_val, y_val,
                scoring: str = "f1", verbose: bool = True) -> pd.DataFrame:
    """Fit every configuration on train and score it on the fixed validation split.

    Returns one row per (model, configuration) with train and validation F1.
    """
    X = _stack(X_train, X_val)
    y = np.concatenate([y_train, y_val])
    fold = np.r_[-np.ones(len(y_train), dtype=int), np.zeros(len(y_val), dtype=int)]
    rows = []
    for name, (est, params) in grid.items():
        t0 = time.time()
        gs = GridSearchCV(est, params, cv=PredefinedSplit(fold), scoring=scoring, return_train_score=True,
                          refit=False, n_jobs=1)
        gs.fit(X, y)
        for p, tr, va in zip(gs.cv_results_["params"], gs.cv_results_["mean_train_score"],
                             gs.cv_results_["mean_test_score"]):
            rows.append({"model": name, "params": p, "train_f1": tr, "val_f1": va})
        if verbose:
            print(f"  {name:20s} {len(gs.cv_results_['params']):3d} configs  {time.time() - t0:6.0f} s", flush=True)
    return pd.DataFrame(rows)


def selection_score(val_f1: float, train_f1: float) -> float:
    """Thesis rule for picking a configuration: validation F1 minus a penalty for the train/validation gap that
    grows with the training score. Configurations with train F1 >= 0.95 get 0, so memorising models are never
    picked even when their validation score is high."""
    if train_f1 >= 0.95:
        return 0.0
    return val_f1 - abs(train_f1 - val_f1) * np.exp(train_f1)


def best_per_model(results: pd.DataFrame, rule: str = "thesis") -> pd.DataFrame:
    """Best configuration of each model, by the thesis selection score or by plain validation F1."""
    r = results.copy()
    r["selection"] = [selection_score(v, t) for v, t in zip(r["val_f1"], r["train_f1"])]
    key = "selection" if rule == "thesis" else "val_f1"
    best = r.loc[r.groupby("model")[key].idxmax()]
    return best.sort_values(key, ascending=False).set_index("model")


def scores(y_true, y_pred) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def evaluate_on_test(models: Mapping[str, object], X_fit, y_fit, X_test, y_test) -> tuple[pd.DataFrame, dict]:
    """Refit each model on train + validation and score it once on the test split."""
    rows, cms = [], {}
    for name, est in models.items():
        m = clone(est).fit(X_fit, y_fit)
        pred = m.predict(X_test)
        rows.append({"model": name, **scores(y_test, pred)})
        cms[name] = confusion_matrix(y_test, pred, labels=[0, 1])
    return pd.DataFrame(rows).set_index("model"), cms


def monte_carlo(models: Mapping[str, object], df: pd.DataFrame, build: FeatureBuilder, n_splits: int = 100,
                test_size: float = 0.2, seed: int = SEED, text_col: str = "clean") -> pd.DataFrame:
    """Repeat split -> features -> fit -> score n_splits times on fresh stratified group splits.

    Features are rebuilt inside each split from that split's training texts, so nothing from the test part
    leaks into the vocabulary or the TF-IDF weights. Returns one row per (split, model).
    """
    groups = df[["group", "label"]].drop_duplicates("group").reset_index(drop=True)
    splitter = StratifiedShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=seed)
    rows = []
    for it, (tr_idx, te_idx) in enumerate(splitter.split(groups["group"], groups["label"]), start=1):
        tr = df[df["group"].isin(set(groups["group"].iloc[tr_idx]))]
        te = df[df["group"].isin(set(groups["group"].iloc[te_idx]))]
        X_tr, X_te = build(tr[text_col].tolist(), te[text_col].tolist())
        for name, est in models.items():
            pred = clone(est).fit(X_tr, tr["label"].to_numpy()).predict(X_te)
            rows.append({"split": it, "model": name, **scores(te["label"].to_numpy(), pred)})
    return pd.DataFrame(rows)


def summarise(mc: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation over Monte Carlo splits."""
    agg = mc.groupby("model")[["accuracy", "precision", "recall", "f1"]].agg(["mean", "std"])
    return agg.sort_values(("f1", "mean"), ascending=False)
