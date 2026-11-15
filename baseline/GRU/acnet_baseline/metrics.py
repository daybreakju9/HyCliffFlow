from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass(frozen=True)
class ThresholdSelection:
    threshold: float
    score: float
    metrics: dict[str, float]


def _validated_arrays(labels, probabilities) -> tuple[np.ndarray, np.ndarray]:
    labels_array = np.asarray(labels, dtype=np.int64).reshape(-1)
    probability_array = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if labels_array.size == 0 or labels_array.size != probability_array.size:
        raise ValueError("labels and probabilities must be non-empty and equally sized")
    if set(np.unique(labels_array).tolist()) != {0, 1}:
        raise ValueError("metric evaluation requires both classes 0 and 1")
    if not np.isfinite(probability_array).all():
        raise ValueError("probabilities must be finite")
    if ((probability_array < 0.0) | (probability_array > 1.0)).any():
        raise ValueError("probabilities must be in [0, 1]")
    return labels_array, probability_array


def compute_metrics(labels, probabilities, threshold: float) -> dict[str, float]:
    labels_array, probability_array = _validated_arrays(labels, probabilities)
    threshold = float(threshold)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be in [0, 1]")
    predictions = (probability_array >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(
        labels_array, predictions, labels=[0, 1]
    ).ravel()
    specificity = float(tn / (tn + fp)) if tn + fp else 0.0
    return {
        "BA": float(balanced_accuracy_score(labels_array, predictions)),
        "Accuracy": float(accuracy_score(labels_array, predictions)),
        "Precision": float(
            precision_score(labels_array, predictions, zero_division=0)
        ),
        "Recall": float(recall_score(labels_array, predictions, zero_division=0)),
        "Specificity": specificity,
        "F1": float(f1_score(labels_array, predictions, zero_division=0)),
        "MCC": float(matthews_corrcoef(labels_array, predictions)),
        "ROC-AUC": float(roc_auc_score(labels_array, probability_array)),
    }


def _threshold_candidates(probabilities: np.ndarray) -> list[float]:
    unique = np.unique(probabilities)
    midpoints = ((unique[:-1] + unique[1:]) / 2.0).tolist()
    return sorted(set([0.0, 0.5, 1.0, *unique.tolist(), *midpoints]))


def select_threshold(
    labels,
    probabilities,
    objective: str = "BA",
) -> ThresholdSelection:
    labels_array, probability_array = _validated_arrays(labels, probabilities)
    if objective not in {"BA", "F1", "MCC"}:
        raise ValueError("threshold objective must be BA, F1, or MCC")
    selections = []
    for threshold in _threshold_candidates(probability_array):
        metrics = compute_metrics(labels_array, probability_array, threshold)
        selections.append(
            ThresholdSelection(
                threshold=float(threshold),
                score=float(metrics[objective]),
                metrics=metrics,
            )
        )
    return max(
        selections,
        key=lambda item: (
            item.score,
            -abs(item.threshold - 0.5),
            -item.threshold,
        ),
    )

