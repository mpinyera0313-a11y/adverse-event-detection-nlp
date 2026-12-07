"""Classifiers and hyperparameter grids searched in the thesis.

The thesis had 388 calls. The public stand-in has about 21,000 sentences, so the grids of the slowest models
(SVM, gradient boosting, MLP, the voting ensembles that contain an SVM) are trimmed here; every trimmed grid is
marked. The model families are the same.

The stand-in is 20% positive while the thesis calls were about half and half, so the grids also try
class_weight="balanced" where the model supports it.
"""
from __future__ import annotations

from sklearn.ensemble import BaggingClassifier, GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

SEED = 42


def _voting(estimators):
    return VotingClassifier(estimators=estimators, voting="hard")


def model_grid(dense: bool) -> dict[str, tuple[object, dict]]:
    """Name -> (estimator, parameter grid). dense=False is TF-IDF (sparse, non-negative); dense=True is word2vec."""
    lr = LogisticRegression(max_iter=2000)
    svm = LinearSVC()
    rf = RandomForestClassifier(random_state=SEED)
    knn = KNeighborsClassifier()
    grid = {
        "logistic_regression": (lr, {"C": [0.1, 0.5, 1, 2, 5, 10, 20], "solver": ["lbfgs", "liblinear"],
                                     "class_weight": [None, "balanced"]}),
        # trimmed: thesis searched SVC(C=1..25, kernel=rbf|linear)
        "linear_svm": (svm, {"C": [0.05, 0.1, 0.5, 1, 5], "class_weight": [None, "balanced"]}),
        # trimmed: thesis searched n_estimators 50 to 300 and max_depth None/5/10/20
        "random_forest": (rf, {"n_estimators": [200], "criterion": ["gini", "entropy"], "max_depth": [None, 20]}),
        "knn": (knn, {"n_neighbors": list(range(1, 50, 4)), "weights": ["uniform", "distance"], "p": [2]}),
        "decision_tree": (DecisionTreeClassifier(random_state=SEED),
                          {"criterion": ["gini", "entropy"], "max_depth": [1, 4, 7, 13, 25, 49],
                           "min_samples_split": [2, 10], "class_weight": [None, "balanced"]}),
        # trimmed: thesis also searched 30 and 50 estimators and max_samples 0.75
        "bagging_knn": (BaggingClassifier(estimator=KNeighborsClassifier(n_neighbors=19), random_state=SEED),
                        {"n_estimators": [10], "max_samples": [0.5, 1.0], "bootstrap": [True, False]}),
        # trimmed: thesis also searched n_estimators 50/150 and learning rate 0.01/0.05
        "gradient_boosting": (GradientBoostingClassifier(random_state=SEED),
                              {"n_estimators": [100], "learning_rate": [0.1], "max_depth": [2, 3]}),
        # trimmed: thesis also searched hidden (50,) and (50, 50) and activation tanh
        "mlp": (MLPClassifier(max_iter=200, early_stopping=True, random_state=SEED),
                {"hidden_layer_sizes": [(100,)], "alpha": [1e-4, 1e-2]}),
        "voting_lr_svm_rf": (_voting([("lr", LogisticRegression(max_iter=2000)), ("svm", LinearSVC()),
                                      ("rf", RandomForestClassifier(n_estimators=100, random_state=SEED))]),
                             {"weights": [(1, 1, 1), (2, 1, 1), (1, 2, 2)]}),
    }
    if not dense:
        # Multinomial naive Bayes needs non-negative counts, so it only runs on TF-IDF.
        grid["naive_bayes"] = (MultinomialNB(), {"alpha": [0.01, 0.1, 0.5, 1.0]})
    return grid


def best_params_estimator(name: str, params: dict, dense: bool):
    """A fresh copy of grid model `name` with `params` set."""
    from sklearn.base import clone
    est = clone(model_grid(dense)[name][0])
    return est.set_params(**params)

