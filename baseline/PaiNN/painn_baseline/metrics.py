"""Validation-threshold selection and fixed Activity Cliff metrics."""

import warnings

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    recall_score,
    roc_auc_score,
)


def metrics_at_threshold(y_true, y_probability, threshold):
    y_true = np.asarray(y_true, dtype=int)
    y_probability = np.asarray(y_probability, dtype=float)
    if y_true.shape != y_probability.shape or y_true.ndim != 1:
        raise ValueError("labels and probabilities must be equal-length one-dimensional arrays")
    if y_true.size == 0:
        raise ValueError("metrics require at least one sample")
    if not np.isfinite(y_probability).all():
        raise ValueError("probabilities contain NaN or Inf")
    y_prediction = (y_probability >= float(threshold)).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_prediction, labels=[0, 1]).ravel()
    if np.unique(y_true).size == 2:
        auc = roc_auc_score(y_true, y_probability)
        pr_auc = average_precision_score(y_true, y_probability)
    else:
        warnings.warn("ROC-AUC is undefined for a single-class split; recording 0.5", RuntimeWarning)
        auc = 0.5
        pr_auc = float(y_true.mean())
    return {
        "BA": float(balanced_accuracy_score(y_true, y_prediction)),
        "TPR": float(recall_score(y_true, y_prediction, zero_division=0)),
        "TNR": float(tn / (tn + fp)) if tn + fp else 0.0,
        "F1": float(f1_score(y_true, y_prediction, zero_division=0)),
        "MCC": float(matthews_corrcoef(y_true, y_prediction)),
        "AUC": float(auc),
        "PR_AUC": float(pr_auc),
        "threshold": float(threshold),
    }


def select_validation_threshold(y_true, y_probability, objective="BA"):
    y_probability = np.asarray(y_probability, dtype=float)
    candidates = np.unique(np.concatenate((
        np.asarray([0.01]),
        np.linspace(0.02, 0.98, 97),
        np.asarray([0.99]),
        y_probability,
    )))
    objective = str(objective).upper()
    if objective not in ("BA", "F1", "MCC"):
        raise ValueError("threshold objective must be BA, F1, or MCC")
    results = [metrics_at_threshold(y_true, y_probability, threshold) for threshold in candidates]
    return max(
        results,
        key=lambda item: (
            item[objective], item["BA"], item["MCC"], -abs(item["threshold"] - 0.5)
        ),
    )


def is_better_checkpoint(candidate, incumbent):
    if incumbent is None:
        return True
    candidate_key = (candidate["BA"], candidate["MCC"], candidate["AUC"], -candidate["BCE"])
    incumbent_key = (incumbent["BA"], incumbent["MCC"], incumbent["AUC"], -incumbent["BCE"])
    return candidate_key > incumbent_key


def class_weights(labels):
    labels = [int(label) for label in labels]
    counts = (labels.count(0), labels.count(1))
    if min(counts) == 0:
        raise ValueError("training split must contain both classes for class weighting")
    total = float(sum(counts))
    return total / (2.0 * counts[0]), total / (2.0 * counts[1])

