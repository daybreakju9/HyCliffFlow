from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import pandas as pd


REQUIRED_DATA_COLUMNS = {
    "molregno1",
    "molregno2",
    "smiles1",
    "smiles2",
    "substituent1",
    "substituent2",
    "core",
    "label",
}
REQUIRED_MANIFEST_COLUMNS = {
    "target_name",
    "random_seed",
    "fold",
    "split",
    "row_id",
    "molregno1",
    "molregno2",
    "label",
}
SPLIT_NAMES = ("train", "validation", "test")
TRUSTED_MANIFEST_SHA256 = {
    ("melanocortin_receptor_4", 0): "8cf40ef886a35a1d56a06f6670c58424f87cdd386e206709cdc3cb9e627cfd10",
    ("mu_opioid_receptor", 0): "6f083089a7bff6f81906b9eb9d52e5d132a736876537f2c6c9763dbe0b6eede1",
    ("thrombin", 0): "fb5f044a0445a81be81b2a4dc6aa18cbf830c0d9ae3a36e6862f9ed822f1300c",
    ("melanocortin_receptor_4", 2026): "0b8b694424442c381e50dd82f3c3181789af6c9e8c069cbc9da5fb8627d98a7c",
    ("mu_opioid_receptor", 2026): "4b1cc85ee6905b2f7b01f9cc7f732d9de7f2495a7beeb9350b2b0bc5c77b0cf2",
    ("thrombin", 2026): "702f8d834f9c64d9e274ce3931a675e16dc94903f8472e6f86e6aeb2a6654f53",
    ("melanocortin_receptor_4", 42): "cf20648f10303a3296e604fd9eb44c682452d9ad4c1f6a2ea83eff5c93deff3f",
    ("mu_opioid_receptor", 42): "864383370595a63e68aeeaac85db6f55a475626d3a9d6ff37145261a7ceaa01c",
    ("thrombin", 42): "b433a4922039ae54c1a4d6b459081cb9fe6488e8b8eee183974bea1ed41ce36a",
}


class DataContractError(RuntimeError):
    """Raised when source data and the fixed split contract disagree."""


@dataclass(frozen=True)
class FixedFold:
    target: str
    seed: int
    fold: int
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def _normalize_labels(series: pd.Series) -> pd.Series:
    mapping = {
        True: 1,
        False: 0,
        1: 1,
        0: 0,
        "1": 1,
        "0": 0,
        "true": 1,
        "false": 0,
        "True": 1,
        "False": 0,
    }
    normalized = series.map(mapping)
    if normalized.isna().any():
        values = sorted(series[normalized.isna()].astype(str).unique().tolist())
        raise DataContractError(f"unsupported label values: {values}")
    return normalized.astype("int64")


def normalized_sha256(path: str | Path) -> str:
    content = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(content).hexdigest()


def load_target_data(target: str, data_dir: str | Path) -> pd.DataFrame:
    path = Path(data_dir) / f"{target}_mmps.csv"
    if not path.is_file():
        raise DataContractError(f"target data file not found: {path}")
    data = pd.read_csv(path)
    missing = REQUIRED_DATA_COLUMNS.difference(data.columns)
    if missing:
        raise DataContractError(f"target data is missing columns: {sorted(missing)}")
    data = data.copy()
    data.insert(0, "row_id", range(len(data)))
    data["label"] = _normalize_labels(data["label"])
    return data


def _load_metadata(seed_dir: Path, target: str, seed: int) -> dict:
    path = seed_dir / "split_metadata.json"
    if not path.is_file():
        raise DataContractError(f"split metadata not found: {path}")
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if int(metadata.get("random_seed", -1)) != int(seed):
        raise DataContractError("metadata random_seed does not match requested seed")
    if int(metadata.get("n_splits", -1)) != 5:
        raise DataContractError("metadata must describe exactly 5 folds")
    if target not in metadata.get("targets", {}):
        raise DataContractError(f"target {target!r} is absent from split metadata")
    return metadata


def _validate_selected_fold(current: pd.DataFrame, data: pd.DataFrame) -> None:
    if set(current["split"].unique()) != set(SPLIT_NAMES):
        raise DataContractError("fold must contain train, validation, and test")
    split_ids = {
        name: current.loc[current["split"].eq(name), "row_id"].astype(int).tolist()
        for name in SPLIT_NAMES
    }
    for name, ids in split_ids.items():
        if len(ids) != len(set(ids)):
            raise DataContractError(f"duplicate row_id within {name} split")
    overlap = (
        (set(split_ids["train"]) & set(split_ids["validation"]))
        | (set(split_ids["train"]) & set(split_ids["test"]))
        | (set(split_ids["validation"]) & set(split_ids["test"]))
    )
    if overlap:
        raise DataContractError(f"row_id overlap between splits: {sorted(overlap)[:10]}")
    covered = set().union(*(set(ids) for ids in split_ids.values()))
    expected = set(data["row_id"].tolist())
    if covered != expected:
        raise DataContractError("fold row_ids do not exactly cover the source data")
    manifest_labels = current.set_index("row_id")["label"].astype(int).sort_index()
    source_labels = data.set_index("row_id")["label"].loc[manifest_labels.index]
    if not manifest_labels.equals(source_labels.astype(int)):
        raise DataContractError("manifest labels do not match source labels")


def _validate_manifest_rows(manifest: pd.DataFrame, data: pd.DataFrame) -> None:
    try:
        source = data.set_index("row_id").loc[manifest["row_id"].astype(int)]
    except KeyError as error:
        raise DataContractError("manifest contains an unknown row_id") from error
    for column in ("molregno1", "molregno2", "label"):
        manifest_values = manifest[column].to_numpy()
        source_values = source[column].to_numpy()
        if not (manifest_values == source_values).all():
            raise DataContractError(f"manifest {column} values do not match source data")


def load_fixed_fold(
    target: str,
    seed: int,
    fold: int,
    data_dir: str | Path,
    split_dir: str | Path,
) -> FixedFold:
    if int(seed) not in {42, 0, 2026} and target != "demo":
        raise DataContractError("seed must be one of 42, 0, or 2026")
    if int(fold) not in range(1, 6):
        raise DataContractError("fold must be in the inclusive range 1..5")

    data_path = Path(data_dir) / f"{target}_mmps.csv"
    data = load_target_data(target, data_dir)
    seed_dir = Path(split_dir) / f"seed_{int(seed)}"
    metadata = _load_metadata(seed_dir, target, seed)
    target_metadata = metadata["targets"][target]
    if int(target_metadata["source_rows"]) != len(data):
        raise DataContractError("source row count does not match split metadata")
    if normalized_sha256(data_path) != target_metadata["source_sha256"]:
        raise DataContractError("source SHA-256 does not match split metadata")

    manifest_path = seed_dir / f"{target}_fivefold_splits.csv"
    if not manifest_path.is_file():
        raise DataContractError(f"split manifest not found: {manifest_path}")
    expected_manifest_sha = TRUSTED_MANIFEST_SHA256.get((target, int(seed)))
    if expected_manifest_sha is None:
        expected_manifest_sha = target_metadata.get("manifest_sha256")
    if expected_manifest_sha is None:
        raise DataContractError("no trusted SHA-256 is configured for this split manifest")
    if normalized_sha256(manifest_path) != expected_manifest_sha:
        raise DataContractError("split manifest SHA-256 does not match the trusted fixed manifest")
    manifest = pd.read_csv(manifest_path)
    missing = REQUIRED_MANIFEST_COLUMNS.difference(manifest.columns)
    if missing:
        raise DataContractError(f"split manifest is missing columns: {sorted(missing)}")
    if set(manifest["target_name"].astype(str)) != {target}:
        raise DataContractError("manifest target_name does not match requested target")
    if set(manifest["random_seed"].astype(int)) != {int(seed)}:
        raise DataContractError("manifest random_seed does not match requested seed")
    _validate_manifest_rows(manifest, data)

    current = manifest.loc[manifest["fold"].astype(int).eq(int(fold))].copy()
    _validate_selected_fold(current, data)
    if int(target_metadata["manifest_rows"]) != len(manifest):
        raise DataContractError("manifest row count does not match split metadata")

    indexed = data.set_index("row_id", drop=False)

    def select(name: str) -> pd.DataFrame:
        ids = current.loc[current["split"].eq(name), "row_id"].astype(int).tolist()
        return indexed.loc[ids].reset_index(drop=True).copy()

    return FixedFold(
        target=target,
        seed=int(seed),
        fold=int(fold),
        train=select("train"),
        validation=select("validation"),
        test=select("test"),
    )
