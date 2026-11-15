from __future__ import annotations

import re
import os
from pathlib import Path

import pandas as pd

from baseline.data import FixedFold, SPLIT_NAMES, load_fixed_fold, load_target_data


FAILED_SAMPLE_COLUMNS = (
    "row_id",
    "target",
    "SMILES1",
    "SMILES2",
    "core",
    "sub1",
    "sub2",
    "failure_reason",
)
MATCHED_FAILURE_COLUMNS = (
    "target",
    "seed",
    "fold",
    "row_id",
    "representation",
    "field",
    "smiles",
    "error",
)


def _atomic_audit_csv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def build_alignment_records(
    fixed_fold: FixedFold,
    joint_ids: dict[str, set[int]] | None = None,
    sep_ids: dict[str, set[int]] | None = None,
) -> pd.DataFrame:
    source = {
        name: set(getattr(fixed_fold, name)["row_id"].astype(int).tolist())
        for name in SPLIT_NAMES
    }
    joint_source_only = joint_ids is None
    sep_validated = sep_ids is not None
    joint_ids = source if joint_source_only else joint_ids
    sep_ids = source if sep_ids is None else sep_ids
    records = []
    for split in SPLIT_NAMES:
        joint = set(joint_ids[split])
        separated = set(sep_ids[split])
        records.append(
            {
                "target": fixed_fold.target,
                "seed": fixed_fold.seed,
                "fold": fixed_fold.fold,
                "split": split,
                "num_joint": len(joint),
                "num_sep": len(separated),
                "num_intersection": len(joint & separated),
                "num_joint_only": len(joint - separated),
                "num_sep_only": len(separated - joint),
                "joint_representation_status": (
                    "unavailable_source_row_ids_only" if joint_source_only else "validated"
                ),
                "sep_representation_status": "validated" if sep_validated else "source_row_ids_only",
            }
        )
    return pd.DataFrame.from_records(records)


def _molecule_ids(data: pd.DataFrame) -> set:
    return set(data["molregno1"].tolist()) | set(data["molregno2"].tolist())


def build_leakage_record(fixed_fold: FixedFold) -> dict[str, int | str]:
    train_ids = set(fixed_fold.train["row_id"].astype(int))
    validation_ids = set(fixed_fold.validation["row_id"].astype(int))
    test_ids = set(fixed_fold.test["row_id"].astype(int))
    return {
        "target": fixed_fold.target,
        "seed": fixed_fold.seed,
        "fold": fixed_fold.fold,
        "train_validation_pair_overlap": len(train_ids & validation_ids),
        "train_test_pair_overlap": len(train_ids & test_ids),
        "validation_test_pair_overlap": len(validation_ids & test_ids),
        "train_test_molecule_overlap_count": len(
            _molecule_ids(fixed_fold.train) & _molecule_ids(fixed_fold.test)
        ),
    }


def _official_attachment_normalization(smiles: str) -> str:
    return re.sub(r"R\d", "*", str(smiles)).replace("[*]", "*")


def find_failed_samples(data: pd.DataFrame, target: str) -> pd.DataFrame:
    try:
        from BaseFunctions_NN import MolGraph
    except ModuleNotFoundError as error:
        raise RuntimeError("RDKit is required for MPNN_sep structure validation") from error

    failures: dict[int, list[str]] = {}
    for row in data.itertuples(index=False):
        for column in ("core", "substituent1", "substituent2"):
            value = getattr(row, column)
            try:
                MolGraph(_official_attachment_normalization(value))
            except Exception as error:  # RDKit exposes several parser exception types.
                failures.setdefault(int(row.row_id), []).append(
                    f"{column}: {type(error).__name__}: {error}"
                )
    records = []
    indexed = data.set_index("row_id")
    for row_id, reasons in failures.items():
        row = indexed.loc[row_id]
        records.append(
            {
                "row_id": row_id,
                "target": target,
                "SMILES1": row["smiles1"],
                "SMILES2": row["smiles2"],
                "core": row["core"],
                "sub1": row["substituent1"],
                "sub2": row["substituent2"],
                "failure_reason": "; ".join(reasons),
            }
        )
    return pd.DataFrame.from_records(records, columns=FAILED_SAMPLE_COLUMNS)


def write_split_audits(
    data_dir: str | Path,
    split_dir: str | Path,
    result_dir: str | Path,
    targets: list[str],
    seeds: list[int],
    validate_structures: bool = True,
) -> dict[str, Path]:
    audit_dir = Path(result_dir) / "audits"
    audit_dir.mkdir(parents=True, exist_ok=True)
    alignment_frames = []
    leakage_records = []
    failure_frames = []
    for target in targets:
        data = load_target_data(target, data_dir)
        if validate_structures:
            target_failures = find_failed_samples(data, target)
            failure_frames.append(target_failures)
            valid_sep_ids = set(data["row_id"].astype(int)) - set(
                target_failures["row_id"].astype(int)
            )
        else:
            valid_sep_ids = set(data["row_id"].astype(int))
        for seed in seeds:
            for fold_number in range(1, 6):
                fixed_fold = load_fixed_fold(target, seed, fold_number, data_dir, split_dir)
                sep_ids = {
                    split: set(getattr(fixed_fold, split)["row_id"].astype(int)) & valid_sep_ids
                    for split in SPLIT_NAMES
                }
                alignment_frames.append(build_alignment_records(fixed_fold, sep_ids=sep_ids))
                leakage_records.append(build_leakage_record(fixed_fold))

    alignment = pd.concat(alignment_frames, ignore_index=True)
    leakage = pd.DataFrame.from_records(leakage_records)
    failed = (
        pd.concat(failure_frames, ignore_index=True)
        if failure_frames
        else pd.DataFrame(columns=FAILED_SAMPLE_COLUMNS)
    )
    paths = {
        "alignment": audit_dir / "split_alignment.csv",
        "leakage": audit_dir / "leakage_audit.csv",
        "failed": audit_dir / "failed_samples.csv",
    }
    alignment.to_csv(paths["alignment"], index=False)
    leakage.to_csv(paths["leakage"], index=False)
    failed.to_csv(paths["failed"], index=False)
    if not failed.empty:
        raise RuntimeError(
            f"{len(failed)} samples could not be represented; see {paths['failed']}"
        )
    return paths


def write_matched_audits(
    data_dir: str | Path,
    split_dir: str | Path,
    result_dir: str | Path,
    targets: list[str],
    seeds: list[int],
) -> dict[str, Path]:
    try:
        from BaseFunctions_NN import MolGraph
    except ModuleNotFoundError as error:
        raise RuntimeError("PyTorch and RDKit are required for representation audit") from error

    audit_dir = Path(result_dir) / "audits"
    audit_dir.mkdir(parents=True, exist_ok=True)
    alignment_records, leakage_records, raw_failures = [], [], []
    fields = {
        "MMP": ("smiles1", "smiles2"),
        "SUB": ("core", "substituent1", "substituent2"),
    }
    for target in targets:
        data = load_target_data(target, data_dir)
        failed_ids = {"MMP": set(), "SUB": set()}
        for row in data.itertuples(index=False):
            for representation, names in fields.items():
                for field in names:
                    smiles = str(getattr(row, field))
                    try:
                        MolGraph(_official_attachment_normalization(smiles))
                    except Exception as error:
                        failed_ids[representation].add(int(row.row_id))
                        raw_failures.append(
                            (target, int(row.row_id), representation, field, smiles, f"{type(error).__name__}: {error}")
                        )
        for seed in seeds:
            for fold_number in range(1, 6):
                fixed = load_fixed_fold(target, seed, fold_number, data_dir, split_dir)
                leakage_records.append(build_leakage_record(fixed))
                for split in SPLIT_NAMES:
                    ids = set(getattr(fixed, split)["row_id"].astype(int))
                    for model, representation in (
                        ("FCNN-MMP", "MMP"),
                        ("FCNN-SUB", "SUB"),
                        ("MPNN-MMP", "MMP"),
                        ("MPNN-SUB", "SUB"),
                    ):
                        missing = ids & failed_ids[representation]
                        alignment_records.append(
                            {
                                "target": target,
                                "seed": seed,
                                "fold": fold_number,
                                "split": split,
                                "representation": model,
                                "expected_rows": len(ids),
                                "available_rows": len(ids - missing),
                                "missing_rows": len(missing),
                            }
                        )
    failure_records = []
    for target, row_id, representation, field, smiles, error in raw_failures:
        for seed in seeds:
            for fold_number in range(1, 6):
                failure_records.append(
                    {
                        "target": target,
                        "seed": seed,
                        "fold": fold_number,
                        "row_id": row_id,
                        "representation": representation,
                        "field": field,
                        "smiles": smiles,
                        "error": error,
                    }
                )
    paths = {
        "alignment": audit_dir / "split_alignment.csv",
        "leakage": audit_dir / "leakage_audit.csv",
        "failed": audit_dir / "failed_samples.csv",
    }
    _atomic_audit_csv(pd.DataFrame(alignment_records), paths["alignment"])
    _atomic_audit_csv(pd.DataFrame(leakage_records), paths["leakage"])
    failures = pd.DataFrame(failure_records, columns=MATCHED_FAILURE_COLUMNS)
    _atomic_audit_csv(failures, paths["failed"])
    if not failures.empty:
        raise RuntimeError(f"representation audit found failures; see {paths['failed']}")
    return paths
