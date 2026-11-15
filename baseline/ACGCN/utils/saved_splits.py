"""Read and validate saved pair-level folds without training dependencies."""
import csv
import hashlib
import json
from pathlib import Path


def load_saved_folds(split_dir, target_name, random_seed, source_path):
    split_dir = Path(split_dir)
    metadata = json.loads((split_dir / 'split_metadata.json').read_text(encoding='utf-8'))
    if metadata['random_seed'] != random_seed:
        raise ValueError('Split seed does not match --random_seed')
    source_path = Path(source_path)
    info = metadata['targets'][target_name]
    source_bytes = source_path.read_bytes()
    # Git on Windows may convert the original LF CSV files to CRLF.
    hashes = {hashlib.sha256(source_bytes).hexdigest(),
              hashlib.sha256(source_bytes.replace(b'\r\n', b'\n')).hexdigest()}
    if info['source_sha256'] not in hashes:
        raise ValueError('Source data SHA256 does not match saved splits: ' + str(source_path))
    with source_path.open(encoding='utf-8', newline='') as handle:
        source = list(csv.DictReader(handle))
    if len(source) != info['source_rows']:
        raise ValueError('Source row count does not match metadata')
    folds = {fold: {part: [] for part in ('train', 'val', 'test')} for fold in range(1, 6)}
    manifest = split_dir / (target_name + '_fivefold_splits.csv')
    with manifest.open(encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    if metadata['n_splits'] != 5 or len(rows) != info['manifest_rows']:
        raise ValueError('Invalid fivefold manifest size')
    for row in rows:
        fold, row_id = int(row['fold']), int(row['row_id'])
        part = 'val' if row['split'] == 'validation' else row['split']
        if row['target_name'] != target_name or int(row['random_seed']) != random_seed:
            raise ValueError('Manifest target or seed mismatch')
        if fold not in folds or part not in folds[fold] or not 0 <= row_id < len(source):
            raise ValueError('Invalid fold, split or row_id in manifest')
        source_label = {'False': '0', 'True': '1'}.get(source[row_id]['label'], source[row_id]['label'])
        if (any(row[key] != source[row_id][key] for key in ('molregno1', 'molregno2'))
                or row['label'] != source_label):
            raise ValueError('Manifest identity mismatch at row_id ' + str(row_id))
        folds[fold][part].append(row_id)
    test_ids = []
    for fold, parts in folds.items():
        ids = [row_id for part in parts.values() for row_id in part]
        if any(not part for part in parts.values()) or len(ids) != len(source) or set(ids) != set(range(len(source))):
            raise ValueError('Fold {} must partition all source rows exactly once'.format(fold))
        test_ids.extend(parts['test'])
    if len(test_ids) != len(source) or set(test_ids) != set(range(len(source))):
        raise ValueError('Test folds must cover all source rows exactly once')
    return folds
