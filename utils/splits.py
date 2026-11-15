import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split


def build_fivefold_splits(data, random_seed, validation_fraction=0.2):
    """Build the exact train/validation/test partitions used for fivefold runs."""
    if not 0.0 < float(validation_fraction) < 1.0:
        raise ValueError("VALIDATION_FRACTION must be between 0 and 1")
    if "label" not in data.columns:
        raise ValueError("Fivefold splitting requires a label column")

    source = data.copy()
    source["_split_row_id"] = np.arange(len(source), dtype=np.int64)
    splitter = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=int(random_seed),
    )
    folds = []

    for fold, (train_val_idx, test_idx) in enumerate(
        splitter.split(source, source["label"]), start=1
    ):
        train_val_data = source.iloc[train_val_idx].reset_index(drop=True)
        test_data = source.iloc[test_idx].reset_index(drop=True)
        try:
            train_data, validation_data = train_test_split(
                train_val_data,
                test_size=float(validation_fraction),
                random_state=int(random_seed) + fold,
                stratify=train_val_data["label"],
            )
            validation_stratified = True
        except ValueError:
            train_data, validation_data = train_test_split(
                train_val_data,
                test_size=float(validation_fraction),
                random_state=int(random_seed) + fold,
                stratify=None,
            )
            validation_stratified = False

        folds.append(
            {
                "fold": fold,
                "train": train_data.drop(columns="_split_row_id").reset_index(drop=True),
                "validation": validation_data.drop(columns="_split_row_id").reset_index(drop=True),
                "test": test_data.drop(columns="_split_row_id").reset_index(drop=True),
                "train_row_ids": train_data["_split_row_id"].astype(int).tolist(),
                "validation_row_ids": validation_data["_split_row_id"].astype(int).tolist(),
                "test_row_ids": test_data["_split_row_id"].astype(int).tolist(),
                "validation_stratified": validation_stratified,
            }
        )

    return folds


def _manifest_records(folds, data, target_name, random_seed):
    audit_columns = [
        column for column in ("molregno1", "molregno2", "label")
        if column in data.columns
    ]
    records = []
    for fold_data in folds:
        for split_name, ids_key in (
            ("train", "train_row_ids"),
            ("validation", "validation_row_ids"),
            ("test", "test_row_ids"),
        ):
            row_ids = fold_data[ids_key]
            selected = data.iloc[row_ids][audit_columns].copy()
            selected.insert(0, "row_id", row_ids)
            selected.insert(0, "split", split_name)
            selected.insert(0, "fold", fold_data["fold"])
            selected.insert(0, "random_seed", int(random_seed))
            selected.insert(0, "target_name", target_name)
            records.append(selected.reset_index(drop=True))
    return pd.concat(records, ignore_index=True)


def export_fivefold_splits(
    folds,
    data,
    target_name,
    random_seed,
    validation_fraction,
    output_root,
    source_path,
):
    """Write a long-form split manifest and cumulative metadata for one target."""
    output_dir = Path(output_root) / "seed_{}".format(int(random_seed))
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "{}_fivefold_splits.csv".format(target_name)
    metadata_path = output_dir / "split_metadata.json"

    manifest = _manifest_records(folds, data, target_name, random_seed)
    manifest.to_csv(manifest_path, index=False)

    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    else:
        metadata = {
            "targets": {},
            "validation_stratified": {},
        }

    metadata.update(
        {
            "random_seed": int(random_seed),
            "n_splits": 5,
            "shuffle": True,
            "validation_fraction": float(validation_fraction),
            "split_level": "molecular_pair",
        }
    )

    source_path = Path(source_path)
    source_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
    metadata["targets"][target_name] = {
        "source": source_path.as_posix(),
        "source_sha256": source_hash,
        "source_rows": int(len(data)),
        "manifest": manifest_path.as_posix(),
        "manifest_rows": int(len(manifest)),
    }
    for fold_data in folds:
        key = "{}:fold_{}".format(target_name, fold_data["fold"])
        metadata["validation_stratified"][key] = bool(
            fold_data["validation_stratified"]
        )
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest_path, metadata_path
