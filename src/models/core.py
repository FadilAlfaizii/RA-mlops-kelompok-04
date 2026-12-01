"""PSD model factories and metrics for the team feature table."""

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.data.dataset import LABELS


def metric_bundle(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    recalls = recall_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    matrix = confusion_matrix(y_true, y_pred, labels=LABELS)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "per_class_recall": dict(zip(LABELS, recalls.tolist())),
        "confusion_matrix": matrix.tolist(),
        "escalated_as_tense": int(matrix[2, 1]),
        "escalated_identified": int(matrix[2, 2]),
    }


def make_classifier(kind: str):
    if kind == "majority":
        return DummyClassifier(strategy="most_frequent")
    prep = [SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()]
    if kind == "logistic":
        estimator = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)
    elif kind == "svm":
        estimator = SVC(C=1.0, gamma="scale", kernel="rbf", class_weight="balanced")
    else:
        raise ValueError(kind)
    return make_pipeline(*prep, estimator)
