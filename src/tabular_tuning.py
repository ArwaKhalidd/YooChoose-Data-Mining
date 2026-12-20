"""Hyperparameter tuning helpers for the generic tabular ML tab.

Uses RandomizedSearchCV on the training set only (the test set is never touched).
Nothing here depends on a specific dataset.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import (
    KFold,
    ParameterGrid,
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)

# Large training sets are subsampled during the SEARCH only (the final model is refit on all rows).
SEARCH_SAMPLE_CAP = 20_000

PARAM_GRIDS = {
    "Logistic Regression": {"C": [0.01, 0.1, 1, 10, 100]},
    "Ridge Regression": {"alpha": [0.01, 0.1, 1, 10, 100]},
    "Decision Tree": {
        "max_depth": [3, 5, 8, 10, 15, None],
        "min_samples_split": [2, 5, 10, 20],
        "min_samples_leaf": [1, 2, 5, 10],
    },
    "Random Forest": {
        "n_estimators": [100, 200, 300],
        "max_depth": [None, 8, 12, 20],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
    },
}


def _native(value):
    """Convert numpy scalars to plain Python so the result is JSON-safe."""
    return value.item() if hasattr(value, "item") else value


def tune_estimator(name, estimator, X, y, task, n_iter=10, cv=3, random_state=42):
    """Tune one model with RandomizedSearchCV.

    Returns (model, info):
      model -> the tuned model refit on ALL training rows (or the original model if tuning
               was skipped, e.g. no grid for this model or too few samples in a class)
      info  -> dict with best_params / cv_score / scoring, or None if skipped
    task is "classification" (y = integer-encoded labels) or "regression".
    """
    grid = PARAM_GRIDS.get(name)
    if not grid:
        return estimator, None

    y_arr = np.asarray(y)
    X_df = X.reset_index(drop=True)

    # Subsample large training sets for the search only.
    if len(X_df) > SEARCH_SAMPLE_CAP:
        strat = y_arr if task == "classification" else None
        try:
            Xs, _, ys, _ = train_test_split(
                X_df, y_arr, train_size=SEARCH_SAMPLE_CAP, stratify=strat, random_state=random_state
            )
        except ValueError:
            Xs, _, ys, _ = train_test_split(
                X_df, y_arr, train_size=SEARCH_SAMPLE_CAP, random_state=random_state
            )
    else:
        Xs, ys = X_df, y_arr

    if task == "classification":
        n_classes = len(np.unique(ys))
        n_splits = min(int(cv), int(np.bincount(ys.astype(int)).min()))
        if n_splits < 2:
            return estimator, None  # a class has fewer than 2 samples -> cannot cross-validate
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        scoring = "f1" if n_classes == 2 else "f1_weighted"
    else:
        n_splits = int(cv)
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        scoring = "r2"

    # Avoid nested parallelism: the search runs in parallel, the model inside it does not.
    base = clone(estimator)
    if "n_jobs" in base.get_params():
        base.set_params(n_jobs=1)

    n_iter = max(1, min(int(n_iter), len(ParameterGrid(grid))))
    search = RandomizedSearchCV(
        base, grid, n_iter=n_iter, scoring=scoring, cv=splitter,
        random_state=random_state, n_jobs=-1, refit=False,
    )
    search.fit(Xs, ys)

    best_params = {k: _native(v) for k, v in search.best_params_.items()}
    final = clone(estimator).set_params(**best_params)
    final.fit(X_df, y_arr)
    info = {
        "best_params": best_params,
        "cv_score": float(search.best_score_),
        "scoring": scoring,
        "n_iter": n_iter,
        "cv_folds": n_splits,
        "search_rows": int(len(Xs)),
    }
    return final, info