"""Export independent-test PaiNN folds with the mymodel CSV columns."""

import csv
import math
from collections import defaultdict
from pathlib import Path

from sklearn.metrics import average_precision_score


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "valid_test" / "output" / "seed_42"
DESTINATION = Path(r"E:\Daybreak\Desktop\整理\独立数据集测试\PaiNN\fold_metrics.csv")
METRICS = ("BA", "TPR", "TNR", "F1", "MCC", "AUC")
TARGETS = ("mu_opioid_receptor", "melanocortin_receptor_4")


def read_rows(path):
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    folds = read_rows(SOURCE / "fold_metrics.csv")
    predictions = defaultdict(lambda: ([], []))
    for row in read_rows(SOURCE / "predictions.csv"):
        key = (row["target"], int(row["seed"]), int(row["fold"]))
        labels, probabilities = predictions[key]
        labels.append(int(row["label"]))
        probabilities.append(float(row["probability"]))

    by_key = {}
    for row in folds:
        key = (row["target"], int(row["seed"]), int(row["fold"]))
        if key in by_key:
            raise ValueError("duplicate fold: {}".format(key))
        by_key[key] = row
    expected = {(target, 42, fold) for target in TARGETS for fold in range(1, 6)}
    if set(by_key) != expected or set(predictions) != expected:
        raise ValueError("fold and prediction keys differ from expected seed 42 five-fold run")

    output = []
    for key in sorted(expected, key=lambda item: (TARGETS.index(item[0]), item[2])):
        row = by_key[key]
        labels, probabilities = predictions[key]
        if len(labels) != int(row["n_test"]) or set(labels) != {0, 1}:
            raise ValueError("unexpected sample count or labels for {}".format(key))
        from painn_baseline.metrics import metrics_at_threshold
        recalculated = metrics_at_threshold(labels, probabilities, float(row["threshold"]))
        for metric in METRICS:
            if not math.isclose(recalculated[metric], float(row[metric]), abs_tol=1e-12):
                raise ValueError("{} differs from saved metrics for {}".format(metric, key))
        output.append({
            "model": "PaiNN", "target": key[0], "seed": key[1], "fold": key[2],
            "n": len(labels), "threshold": row["threshold"],
            **{metric: row[metric] for metric in METRICS},
            "PR_AUC": average_precision_score(labels, probabilities),
        })

    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    columns = ("model", "target", "seed", "fold", "n", "threshold", *METRICS, "PR_AUC")
    with DESTINATION.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(output)
    print("Wrote {} rows to {}".format(len(output), DESTINATION))


if __name__ == "__main__":
    main()
