import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from aedetect.evaluation import grouped_split, monte_carlo, selection_score
from aedetect.features import tfidf_features


def _toy(n_groups=200, rows_per_group=2, seed=0):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 2, n_groups)
    rows = []
    for g, y in enumerate(labels):
        word = "rash" if y else "fine"
        for r in range(rows_per_group):
            rows.append({"group": g, "label": int(y), "clean": f"{word} patient {g} copy{r}"})
    df = pd.DataFrame(rows)
    df.insert(0, "doc_id", range(len(df)))
    return df


def test_grouped_split_keeps_groups_together_and_sizes():
    df = _toy()
    tr, va, te = grouped_split(df)
    sets = [set(x["group"]) for x in (tr, va, te)]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert len(tr) + len(va) + len(te) == len(df)
    assert abs(len(sets[0]) / 200 - 0.70) < 0.02


def test_selection_score_penalises_gap_and_memorising():
    assert selection_score(0.80, 0.80) == 0.80
    assert selection_score(0.80, 0.90) < 0.80
    assert selection_score(0.90, 0.99) == 0.0


def test_monte_carlo_runs_and_scores_easy_task():
    df = _toy()
    mc = monte_carlo({"lr": LogisticRegression()}, df, tfidf_features, n_splits=3)
    assert len(mc) == 3 and mc["f1"].min() > 0.95
