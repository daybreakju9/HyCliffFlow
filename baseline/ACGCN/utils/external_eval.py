"""Dependency-free preflight and metrics for external checkpoint evaluation."""
import csv
import hashlib
import math
import statistics
from pathlib import Path

from utils.saved_splits import load_saved_folds

METRICS = ('BA', 'TPR', 'TNR', 'F1', 'MCC', 'AUC')
TARGETS = ('thrombin', 'mu_opioid_receptor', 'melanocortin_receptor_4')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_pairs(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError('Empty dataset: ' + str(path))
    labels = {'0': 0, '1': 1, 'False': 0, 'True': 1}
    for row in rows:
        if row['label'] not in labels:
            raise ValueError('Unsupported label: ' + row['label'])
        row['label'] = labels[row['label']]
    if {row['label'] for row in rows} != {0, 1}:
        raise ValueError('External evaluation requires both classes')
    return rows


def make_plan(root, checkpoint_root, model, seed, source, targets):
    root, checkpoint_root = Path(root), Path(checkpoint_root)
    if model not in ('acgcn-mmp', 'acgcn-sub'):
        raise ValueError('Unsupported model')
    if source not in TARGETS or not targets or any(t not in TARGETS or t == source for t in targets):
        raise ValueError('External targets must differ from the source target')
    if len(set(targets)) != len(targets):
        raise ValueError('Duplicate external targets')
    source_path = root / 'data' / (source + '_mmps.csv')
    folds = load_saved_folds(root / 'splits' / ('seed_' + str(seed)), source, seed, source_path)
    source_rows = read_pairs(source_path)
    source_ids = {r[key] for r in source_rows for key in ('molregno1', 'molregno2')}
    source_pairs = {tuple(sorted((r['molregno1'], r['molregno2']))) for r in source_rows}
    checkpoints = []
    for fold in range(1, 6):
        path = checkpoint_root / model / ('seed_' + str(seed)) / source / ('fold_' + str(fold) + '.tar')
        if not path.is_file():
            raise FileNotFoundError('Missing source checkpoint: ' + str(path))
        checkpoints.append(dict(fold=fold, path=str(path.resolve()), sha256=sha256(path),
                                source_train_rows=len(folds[fold]['train'])))
    datasets = []
    for target in targets:
        path = root / 'data' / (target + '_mmps.csv')
        # Validate against the saved metadata without using any target checkpoint.
        load_saved_folds(root / 'splits' / ('seed_' + str(seed)), target, seed, path)
        rows = read_pairs(path)
        ids = {r[key] for r in rows for key in ('molregno1', 'molregno2')}
        datasets.append(dict(target=target, path=str(path.resolve()), sha256=sha256(path),
                             rows=len(rows), positives=sum(r['label'] for r in rows),
                             compound_id_overlap=len(ids & source_ids),
                             pair_id_overlap_rows=sum(tuple(sorted((r['molregno1'], r['molregno2']))) in source_pairs for r in rows)))
    return dict(model=model, seed=seed, source_target=source, source_data_sha256=sha256(source_path),
                threshold=0.5, evaluation_scope='full_external_dataset', training=False,
                aggregation='mean and sample SD across five source-fold checkpoints',
                checkpoints=checkpoints, external_datasets=datasets)


def classification_metrics(labels, probabilities, threshold=0.5):
    labels, probabilities = list(labels), list(probabilities)
    if len(labels) != len(probabilities) or not labels:
        raise ValueError('Labels and probabilities must have equal, nonzero lengths')
    if set(labels) != {0, 1}:
        raise ValueError('Both classes must be present')
    if any(not math.isfinite(p) or not 0 <= p <= 1 for p in probabilities):
        raise ValueError('Probabilities must be finite and between zero and one')
    predictions = [int(p >= threshold) for p in probabilities]
    tp = sum(y == 1 and p == 1 for y, p in zip(labels, predictions))
    tn = sum(y == 0 and p == 0 for y, p in zip(labels, predictions))
    fp = sum(y == 0 and p == 1 for y, p in zip(labels, predictions))
    fn = sum(y == 1 and p == 0 for y, p in zip(labels, predictions))
    tpr, tnr = tp / (tp + fn), tn / (tn + fp)
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    # Mann-Whitney AUC with averaged ranks for tied probabilities.
    ordered = sorted(zip(probabilities, labels))
    rank_sum, start = 0.0, 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and ordered[end][0] == ordered[start][0]:
            end += 1
        rank_sum += ((start + 1 + end) / 2) * sum(y for _, y in ordered[start:end])
        start = end
    positives = tp + fn
    auc = (rank_sum - positives * (positives + 1) / 2) / (positives * (tn + fp))
    return dict(BA=(tpr + tnr) / 2, TPR=tpr, TNR=tnr,
                F1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
                MCC=(tp * tn - fp * fn) / denominator if denominator else 0.0,
                AUC=auc, TN=tn, FP=fp, FN=fn, TP=tp)


def summarize(fold_results):
    if len(fold_results) != 5:
        raise ValueError('Expected five source-fold evaluations')
    result = dict(n_source_folds=5)
    for metric in METRICS:
        values = [r[metric] for r in fold_results]
        result[metric + '_mean'] = statistics.mean(values)
        result[metric + '_sd'] = statistics.stdev(values)
    return result


def write_csv(path, rows):
    with Path(path).open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
