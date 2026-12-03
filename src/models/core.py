"""RAVDESS model factories and evaluation metrics."""

from typing import Any

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.data.dataset import LABELS


def metric_bundle(y_true: np.ndarray | list[str], y_pred: np.ndarray | list[str]) -> dict[str, Any]:
    """Compute accuracy, macro-F1, per-class recall, and confusion matrix for RAVDESS."""
    recalls = recall_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    matrix = confusion_matrix(y_true, y_pred, labels=LABELS)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "per_class_recall": dict(zip(LABELS, recalls.tolist())),
        "confusion_matrix": matrix.tolist(),
    }


def make_classifier(kind: str, **params: Any) -> DummyClassifier | Pipeline:
    """Build a baseline or preprocessing+classifier pipeline for the six audio features."""
    if kind == "majority":
        return DummyClassifier(strategy=params.get("strategy", "most_frequent"))

    prep = [SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()]
    if kind == "logistic":
        estimator = LogisticRegression(
            C=params.get("C", 1.0),
            class_weight=params.get("class_weight", "balanced"),
            max_iter=params.get("max_iter", 2000),
            random_state=params.get("random_state", 42),
        )
    elif kind == "svm":
        estimator = SVC(
            C=params.get("C", 1.0),
            gamma=params.get("gamma", "scale"),
            kernel=params.get("kernel", "rbf"),
            class_weight=params.get("class_weight", "balanced"),
            probability=params.get("probability", False),
            random_state=params.get("random_state", 42),
        )
    else:
        raise ValueError(kind)
    return make_pipeline(*prep, estimator)
