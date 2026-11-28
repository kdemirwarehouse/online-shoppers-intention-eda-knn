"""Model zoo. All models share the exact same preprocessing pipeline and CV splits."""

from __future__ import annotations

from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from .features import build_preprocessor

SEED = 42

# Small grids keep the whole benchmark reproducible in a few minutes on a laptop.
PARAM_GRIDS: dict[str, dict[str, list]] = {
    "knn": {
        "model__n_neighbors": [15, 25, 45, 75, 125, 200],
        "model__weights": ["uniform", "distance"],
    },
    "logreg": {"model__C": [0.01, 0.1, 1.0, 10.0]},
    "catboost": {"model__depth": [4, 6], "model__learning_rate": [0.03, 0.08]},
}


def make_model(name: str):
    if name == "knn":
        return KNeighborsClassifier(n_jobs=-1)
    if name == "logreg":
        return LogisticRegression(max_iter=2000, random_state=SEED)
    if name == "catboost":
        return CatBoostClassifier(
            iterations=300,
            random_seed=SEED,
            verbose=0,
            allow_writing_files=False,
            thread_count=-1,
        )
    raise ValueError(f"unknown model: {name}")


def make_pipeline(name: str, columns: list[str]) -> Pipeline:
    return Pipeline([("prep", build_preprocessor(columns)), ("model", make_model(name))])


MODEL_NAMES = list(PARAM_GRIDS)
