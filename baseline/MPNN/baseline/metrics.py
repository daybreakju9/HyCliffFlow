from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from sklearn.metrics import f1_score, matthews_corrcoef, roc_auc_score


METRIC_NAMES = ("BA", "TPR", "TNR", "MCC", "F1", "AUC")


def _as_binary_vector(values: Iterable[int], name: str) -> np.ndarray:
    array = np.asarray(values).reshape(-1).astype(int)
    if not np.isin(array, (0, 1)).all():
        raise ValueError(f"{name} must contain only 0 and 1")
    return array


def evaluate_binary_classification(y_true, y_pred, y_score) -> dict[str, float]:
    true = _as_binary_vector(y_true, "y_true")
    pred = _as_binary_vector(y_pred, "y_pred")
    score = np.asarray(y_score, dtype=float).reshape(-1)
    if not (len(true) == len(pred) == len(score)):
        raise ValueError("y_true, y_pred, and y_score must have equal lengths")
    if not np.isfinite(score).all():
        raise ValueError("y_score must contain only finite values")

    tp = int(np.sum((true == 1) & (pred == 1)))
    tn = int(np.sum((true == 0) & (pred == 0)))
    fp = int(np.sum((true == 0) & (pred == 1)))
    fn = int(np.sum((true == 1) & (pred == 0)))
    tpr = tp / (tp + fn) if tp + fn else 0.0
    tnr = tn / (tn + fp) if tn + fp else 0.0
    auc = float(roc_auc_score(true, score)) if np.unique(true).size == 2 else 0.5
    mcc = 0.0 if np.unique(np.concatenate((true, pred))).size < 2 else float(matthews_corrcoef(true, pred))
    return {
        "BA": float((tpr + tnr) / 2.0),
        "TPR": float(tpr),
        "TNR": float(tnr),
        "MCC": mcc,
        "F1": float(f1_score(true, pred, zero_division=0)),
        "AUC": auc,
    }


def select_validation_threshold(y_true, y_score) -> dict[str, float]:
    true = _as_binary_vector(y_true, "y_true")
    score = np.asarray(y_score, dtype=float).reshape(-1)
    if len(true) != len(score):
        raise ValueError("y_true and y_score must have equal lengths")
    candidates = sorted(set(np.clip(score, 0.0, 1.0).tolist() + [0.5]))
    best = None
    best_rank = None
    for threshold in candidates:
        pred = (score >= threshold).astype(int)
        metrics = evaluate_binary_classification(true, pred, score)
        rank = (
            metrics["BA"],
            metrics["MCC"],
            metrics["F1"],
            -abs(float(threshold) - 0.5),
        )
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best = {"threshold": float(threshold), **metrics}
    if best is None:
        raise ValueError("validation set must not be empty")
    return best
