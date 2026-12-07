"""Draw the two README figures from the CSVs that notebooks 02 to 04 write to reports/results/.

Run from the project root: python reports/make_figures.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS, FIGS = HERE / "results", HERE / "figures"

TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
F1_COLOR, RECALL_COLOR = "#257de0", "#f47230"

MODEL_NAMES = {
    "logistic_regression": "logistic regression", "linear_svm": "linear SVM", "random_forest": "random forest",
    "knn": "kNN", "decision_tree": "decision tree", "bagging_knn": "bagged kNN",
    "gradient_boosting": "gradient boosting", "mlp": "MLP", "voting_lr_svm_rf": "voting (LR, SVM, RF)",
    "naive_bayes": "naive Bayes", "distilbert-base-uncased": "DistilBERT", "bert-base-uncased": "BERT-base",
}

REPRESENTATIONS = {  # display name and row order, same as the README table
    "TF-IDF": "Thesis cleaning, TF-IDF",
    "W2V mean": "Thesis cleaning, mean word2vec",
    "W2V TF-IDF": "Thesis cleaning, TF-IDF-weighted word2vec",
    "W2V mean, unstemmed": "No stemming, mean word2vec",
    "TF-IDF, raw text": "No cleaning, TF-IDF",
}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2,
    "ytick.color": TEXT, "axes.titlecolor": TEXT, "figure.facecolor": "white", "axes.facecolor": "white",
})


def _style(ax) -> None:
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)


def test_figure() -> None:
    """Test F1 and recall: the first-ranked classic model of each representation, then the transformers."""
    classic = pd.read_csv(RESULTS / "classic_test.csv").groupby("representation", sort=False).head(1)
    classic["order"] = classic["representation"].map(list(REPRESENTATIONS).index)
    classic = classic.sort_values("order")
    classic["label"] = classic["representation"].map(REPRESENTATIONS) + "\n" + classic["model"].map(MODEL_NAMES)
    tr = pd.read_csv(RESULTS / "transformer_test.csv")
    tr["label"] = tr["model"].map(MODEL_NAMES) + " (fine-tuned)"
    rows = pd.concat([classic[["label", "f1", "recall"]], tr[["label", "f1", "recall"]]], ignore_index=True)
    ys = list(range(len(rows)))[::-1]
    fig, ax = plt.subplots(figsize=(8.2, 0.62 * len(rows) + 1.4), dpi=150)
    for y, (_, r) in zip(ys, rows.iterrows()):
        ax.plot([min(r.f1, r.recall), max(r.f1, r.recall)], [y, y], color=GRID, lw=2, zorder=1)
        ax.plot(r.recall, y, "o", ms=7, color=RECALL_COLOR, mec="white", mew=1.5, zorder=3)
        ax.plot(r.f1, y, "o", ms=8, color=F1_COLOR, mec="white", mew=1.5, zorder=4)
        if r.f1 >= r.recall:
            ax.text(r.f1 + 0.008, y, f"{r.f1:.3f}", va="center", ha="left", color=TEXT, fontsize=8.5)
        else:
            ax.text(r.f1 - 0.008, y, f"{r.f1:.3f}", va="center", ha="right", color=TEXT, fontsize=8.5)
    ax.set_yticks(ys, rows["label"])
    lo = min(rows["f1"].min(), rows["recall"].min())
    ax.set_xlim(lo - 0.07, 1.0)
    ax.set_xlabel("Score on the held-out test split (3,135 sentences)")
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, ms=7, label=lab)
               for c, lab in ((F1_COLOR, "F1"), (RECALL_COLOR, "recall"))]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=9)
    _style(ax)
    ax.set_title("Test F1 (labelled) and recall", loc="left", fontsize=12, pad=26)
    fig.tight_layout()
    fig.savefig(FIGS / "test_scores.png")
    plt.close(fig)


def monte_carlo_figure() -> None:
    """Mean F1 over 100 random re-splits, with the range that holds 95% of the splits."""
    mc = pd.read_csv(RESULTS / "monte_carlo.csv")
    g = mc.groupby(["representation", "model"])["f1"]
    s = pd.DataFrame({"mean": g.mean(), "lo": g.quantile(0.025), "hi": g.quantile(0.975)}).reset_index()
    s = s.sort_values("mean").reset_index(drop=True)
    s["label"] = s["representation"].map(REPRESENTATIONS) + " · " + s["model"].map(MODEL_NAMES)
    fig, ax = plt.subplots(figsize=(8.2, 0.36 * len(s) + 1.4), dpi=150)
    for y, r in s.iterrows():
        ax.plot([r.lo, r.hi], [y, y], color=F1_COLOR, lw=2, alpha=0.45, solid_capstyle="round")
        ax.plot(r["mean"], y, "o", ms=7, color=F1_COLOR, mec="white", mew=1.5, zorder=3)
    best = s.iloc[-1]
    ax.text(best.hi + 0.004, len(s) - 1, f"{best['mean']:.3f}", va="center", color=TEXT, fontsize=8.5)
    ax.set_yticks(range(len(s)), s["label"])
    ax.set_xlabel(f"Test F1 over {mc['split'].nunique()} random 80/20 splits (dot = mean, line = middle 95%)")
    _style(ax)
    ax.set_title("How much the score moves with the split", loc="left", fontsize=12, pad=10)
    fig.tight_layout()
    fig.savefig(FIGS / "monte_carlo_f1.png")
    plt.close(fig)


if __name__ == "__main__":
    FIGS.mkdir(parents=True, exist_ok=True)
    test_figure()
    monte_carlo_figure()
    print("wrote", FIGS / "test_scores.png", "and", FIGS / "monte_carlo_f1.png")
