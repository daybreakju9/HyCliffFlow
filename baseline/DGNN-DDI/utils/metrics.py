import warnings
import numpy as np
import pandas as pd
from sklearn import metrics

def compute_binary_metrics(labels, probabilities, threshold=0.5):
    labels, probabilities = np.asarray(labels, dtype=int), np.asarray(probabilities, dtype=float)
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = metrics.confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    result = {
        "accuracy": metrics.accuracy_score(labels, predictions),
        "balanced_accuracy": metrics.balanced_accuracy_score(labels, predictions),
        "tpr": tp / (tp + fn) if tp + fn else np.nan,
        "tnr": tn / (tn + fp) if tn + fp else np.nan,
        "precision": metrics.precision_score(labels, predictions, zero_division=0),
        "f1": metrics.f1_score(labels, predictions, zero_division=0),
        "mcc": metrics.matthews_corrcoef(labels, predictions),
        "roc_auc": np.nan,
        "pr_auc": np.nan,
    }
    if np.unique(labels).size == 2:
        result["roc_auc"] = metrics.roc_auc_score(labels, probabilities)
        result["pr_auc"] = metrics.average_precision_score(labels, probabilities)
    else:
        warnings.warn("ROC-AUC and PR-AUC are undefined for a single-class slice", RuntimeWarning)
    return {key: float(value) for key, value in result.items()}

def summarize_fold_metrics(frame):
    rows = []
    for column in frame.select_dtypes(include=[np.number]).columns:
        if column == "fold": continue
        values = frame[column].to_numpy(dtype=float); valid = values[~np.isnan(values)]
        rows.append({"metric": column, "mean": np.nanmean(values),
                     "std": np.nanstd(values, ddof=1) if len(valid) > 1 else 0.0, "valid_folds": len(valid)})
    return pd.DataFrame(rows)
