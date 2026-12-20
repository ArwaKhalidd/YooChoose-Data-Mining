"""Reusable evaluation helpers for generic tabular ML (classification & regression).

Used by pages/ML_Models.py. Nothing here depends on a specific dataset.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def _scores(model, X):
    """Return probability-like scores for ROC/AUC, or None if the model has none."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return None


def evaluate_classifier(model, X_test, y_test_enc, class_labels):
    """Evaluate a fitted classifier.

    Returns (row, details):
      row     -> flat numeric dict for the comparison table
      details -> confusion matrix + ROC curve (binary) for plotting/exporting
    Binary: Precision/Recall/F1 are for the positive class (the 2nd label).
    Multiclass: weighted averages; AUC is one-vs-rest weighted.
    """
    n_classes = len(class_labels)
    labels = list(range(n_classes))
    preds = model.predict(X_test)
    avg = "binary" if n_classes == 2 else "weighted"

    row = {
        "Accuracy": float(accuracy_score(y_test_enc, preds)),
        "Precision": float(precision_score(y_test_enc, preds, average=avg, zero_division=0)),
        "Recall": float(recall_score(y_test_enc, preds, average=avg, zero_division=0)),
        "F1": float(f1_score(y_test_enc, preds, average=avg, zero_division=0)),
    }
    details = {
        "classes": [str(c) for c in class_labels],
        "confusion_matrix": confusion_matrix(y_test_enc, preds, labels=labels).tolist(),
        "roc": None,
    }

    # ROC / AUC (needs scores and at least two classes present in the test set)
    auc = None
    scores = _scores(model, X_test)
    if scores is not None and len(np.unique(y_test_enc)) > 1:
        try:
            if n_classes == 2:
                s = scores[:, 1] if scores.ndim == 2 else scores
                auc = float(roc_auc_score(y_test_enc, s))
                fpr, tpr, _ = roc_curve(y_test_enc, s)
                idx = np.linspace(0, len(fpr) - 1, min(len(fpr), 200)).astype(int)
                details["roc"] = {"fpr": fpr[idx].tolist(), "tpr": tpr[idx].tolist(), "auc": auc}
            elif scores.ndim == 2:
                auc = float(roc_auc_score(y_test_enc, scores, multi_class="ovr",
                                          average="weighted", labels=labels))
        except ValueError:
            auc = None
    if auc is not None:
        row["ROC-AUC"] = auc
    return row, details


def evaluate_regressor(model, X_test, y_test):
    """Evaluate a fitted regressor with MAE, MSE, RMSE and R²."""
    preds = model.predict(X_test)
    mse = float(mean_squared_error(y_test, preds))
    return {
        "R2": float(r2_score(y_test, preds)),
        "MAE": float(mean_absolute_error(y_test, preds)),
        "MSE": mse,
        "RMSE": mse ** 0.5,
    }