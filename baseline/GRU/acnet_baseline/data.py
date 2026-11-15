from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .config import normalize_target
from . import fingerprints


BASE_DATA_COLUMNS = {"molregno1", "molregno2", "label"}
MMP_INPUT_COLUMNS = ("smiles1", "smiles2")
SUB_INPUT_COLUMNS = ("core", "substituent1", "substituent2")
MANIFEST_COLUMNS = {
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

OFFICIAL_SMILES_DICTIONARY = (
    list("0123456789")
    + ["#", "%", "(", ")", "+", "-", ".", "/", "=", "@", "[", "\\", "]"]
    + list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    + list("abcdefghijklmnopqrstuvwxyz")
    + ["STA", "END", "PAD"]
)
OFFICIAL_SMILES_CHARACTERS = {
    token for token in OFFICIAL_SMILES_DICTIONARY if len(token) == 1
}
SUB_SMILES_DICTIONARY = (
    list(OFFICIAL_SMILES_DICTIONARY[:-3])
    + ["*", ":"]
    + list(OFFICIAL_SMILES_DICTIONARY[-3:])
)
SUB_SMILES_CHARACTERS = {
    token for token in SUB_SMILES_DICTIONARY if len(token) == 1
}


class SplitAuditError(ValueError):
    """Raised when a fixed split cannot be proven to match its source data."""


@dataclass(frozen=True)
class FoldBundle:
    target: str
    seed: int
    fold: int
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    audit_rows: list[dict[str, Any]]
    warnings: tuple[str, ...] = ()


class ECFPPairDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        setting: str,
        radius: int = 2,
        n_bits: int = 1024,
    ):
        self.frame = frame.reset_index(drop=True).copy()
        self.setting = validate_setting(setting)
        self.columns = input_columns(self.setting)
        self.radius = int(radius)
        self.n_bits = int(n_bits)
        self.features = torch.stack(
            [
                fingerprints.pair_fingerprint(
                    tuple(str(row[column]) for column in self.columns),
                    self.setting,
                    radius=self.radius,
                    n_bits=self.n_bits,
                )
                for _, row in self.frame.iterrows()
            ]
        )

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        return (
            self.features[index],
            torch.tensor(int(row["label"]), dtype=torch.long),
            torch.tensor(int(row["sample_id"]), dtype=torch.long),
        )


class SmilesTokenizer:
    """The fixed character tokenizer used by the official ACNet GRU/LSTM."""

    def __init__(self, max_length: int, setting: str = "mmp"):
        if int(max_length) < 1:
            raise ValueError("max_length must be positive")
        self.max_length = int(max_length)
        self.setting = validate_setting(setting)
        dictionary = (
            OFFICIAL_SMILES_DICTIONARY
            if self.setting == "mmp"
            else SUB_SMILES_DICTIONARY
        )
        self.tokens = tuple(dictionary)
        self._indices = {token: index for index, token in enumerate(self.tokens)}

    @property
    def vocabulary_size(self) -> int:
        return len(self.tokens)

    def index(self, token: str) -> int:
        try:
            return self._indices[token]
        except KeyError as exc:
            raise ValueError(f"unsupported character/token in official ACNet: {token!r}") from exc

    def encode(self, smiles: str) -> torch.Tensor:
        smiles = str(smiles)
        if len(smiles) > self.max_length:
            raise ValueError(
                f"SMILES length {len(smiles)} exceeds configured maximum "
                f"{self.max_length}: {smiles!r}"
            )
        encoded = [self.index("STA")]
        encoded.extend(self.index(character) for character in smiles)
        encoded.append(self.index("END"))
        encoded.extend(
            [self.index("PAD")] * (self.max_length + 2 - len(encoded))
        )
        return torch.tensor(encoded, dtype=torch.long)


class PairDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        setting: str,
        tokenizers: tuple[SmilesTokenizer, ...],
    ):
        self.frame = frame.reset_index(drop=True).copy()
        self.setting = validate_setting(setting)
        self.columns = input_columns(self.setting)
        self.tokenizers = tuple(tokenizers)
        if len(self.tokenizers) != len(self.columns):
            raise ValueError(
                f"{self.setting} requires {len(self.columns)} tokenizers, "
                f"got {len(self.tokenizers)}"
            )

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        inputs = tuple(
            tokenizer.encode(row[column])
            for column, tokenizer in zip(self.columns, self.tokenizers)
        )
        return inputs, int(row["label"]), int(row["sample_id"])


class MMPDataset(PairDataset):
    """Backward-compatible two-full-SMILES dataset."""

    def __init__(
        self,
        frame: pd.DataFrame,
        tokenizer1: SmilesTokenizer,
        tokenizer2: SmilesTokenizer | None = None,
    ):
        super().__init__(frame, "mmp", (tokenizer1, tokenizer2 or tokenizer1))


def validate_setting(setting: str) -> str:
    normalized = setting.strip().lower()
    if normalized not in {"mmp", "sub"}:
        raise ValueError("unknown setting; choose one of: mmp, sub")
    return normalized


def input_columns(setting: str) -> tuple[str, ...]:
    return MMP_INPUT_COLUMNS if validate_setting(setting) == "mmp" else SUB_INPUT_COLUMNS


def _require_columns(frame: pd.DataFrame, required: set[str], source: Path) -> None:
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise SplitAuditError(f"{source} is missing required columns: {missing}")


def _strict_integers(
    series: pd.Series, field: str, source: Path
) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    values = numeric.to_numpy(dtype=float)
    if numeric.isna().any() or not np.isfinite(values).all():
        raise SplitAuditError(f"{field} must contain integers in {source}")
    if not np.equal(values, np.floor(values)).all():
        raise SplitAuditError(f"{field} must contain integers in {source}")
    return pd.Series(values.astype("int64"), index=series.index)


def _normalize_labels(series: pd.Series, source: Path) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    values = numeric.to_numpy(dtype=float)
    if (
        numeric.isna().any()
        or not np.isfinite(values).all()
        or not np.equal(values, np.floor(values)).all()
    ):
        raise SplitAuditError(f"{source} contains non-binary labels")
    labels = pd.Series(values.astype("int64"), index=series.index)
    if not set(labels.unique()).issubset({0, 1}):
        raise SplitAuditError(f"{source} contains labels outside 0/1")
    return labels


def _validate_smiles(
    data: pd.DataFrame,
    source: Path,
    columns: tuple[str, ...],
    _characters: set[str] | None = None,
) -> None:
    for column in columns:
        input_kind = "SMILES" if column.startswith("smiles") else "SUB"
        if data[column].isna().any():
            raise SplitAuditError(
                f"{source} contains missing {input_kind} input in {column}"
            )
        for row_id, value in data[column].items():
            if not isinstance(value, str) or not value.strip():
                raise SplitAuditError(
                    f"{source} contains non-string/empty {input_kind} input "
                    f"at row {row_id}, {column}"
                )


def _metadata_warnings(
    data_path: Path, split_root: Path, target: str, seed: int
) -> tuple[str, ...]:
    metadata_path = split_root / f"seed_{seed}" / "split_metadata.json"
    if not metadata_path.exists():
        return (f"split metadata is absent: {metadata_path}",)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    recorded = metadata.get("targets", {}).get(target, {}).get("source_sha256")
    if not recorded:
        return (f"source_sha256 is absent for {target} in {metadata_path}",)
    actual = hashlib.sha256(data_path.read_bytes()).hexdigest()
    if actual != str(recorded).lower():
        return (
            f"source SHA-256 mismatch for {target}: metadata={recorded}, actual={actual}; "
            "row-level manifest validation passed",
        )
    return ()


def _validate_fold_manifest(
    data: pd.DataFrame,
    manifest: pd.DataFrame,
    target: str,
    seed: int,
    fold: int,
    manifest_path: Path,
) -> dict[str, pd.DataFrame]:
    if manifest.empty:
        raise SplitAuditError(
            f"no manifest rows for target={target}, seed={seed}, fold={fold}"
        )
    if set(manifest["target_name"].astype(str)) != {target}:
        raise SplitAuditError(f"target mismatch in {manifest_path} for fold {fold}")
    if set(manifest["random_seed"].tolist()) != {seed}:
        raise SplitAuditError(f"seed mismatch in {manifest_path} for fold {fold}")
    if set(manifest["fold"].tolist()) != {fold}:
        raise SplitAuditError(f"fold mismatch in {manifest_path}")
    unknown_splits = set(manifest["split"].astype(str)).difference(SPLIT_NAMES)
    if unknown_splits:
        raise SplitAuditError(f"unknown split names in {manifest_path}: {unknown_splits}")

    row_ids = manifest["row_id"].astype("int64")
    if row_ids.duplicated().any():
        duplicates = sorted(row_ids[row_ids.duplicated(keep=False)].unique().tolist())
        raise SplitAuditError(f"duplicate row_id values in fold {fold}: {duplicates[:10]}")
    if (row_ids < 0).any() or (row_ids >= len(data)).any():
        raise SplitAuditError(f"row_id out of range in fold {fold}")
    expected_ids = set(range(len(data)))
    actual_ids = set(row_ids.tolist())
    if actual_ids != expected_ids:
        missing = sorted(expected_ids.difference(actual_ids))
        extra = sorted(actual_ids.difference(expected_ids))
        raise SplitAuditError(
            f"fold {fold} does not cover the source data; missing={missing[:10]}, "
            f"extra={extra[:10]}"
        )

    selected = data.iloc[row_ids].reset_index(drop=True)
    for column in ("molregno1", "molregno2"):
        expected = selected[column].astype("int64")
        observed = manifest[column].astype("int64")
        if not expected.equals(observed.reset_index(drop=True)):
            raise SplitAuditError(f"{column} mismatch in fold {fold}")
    observed_labels = _normalize_labels(manifest["label"], manifest_path).reset_index(
        drop=True
    )
    if not selected["label"].reset_index(drop=True).equals(observed_labels):
        raise SplitAuditError(f"label mismatch in fold {fold}")

    frames: dict[str, pd.DataFrame] = {}
    for split_name in SPLIT_NAMES:
        mask = manifest["split"].astype(str).eq(split_name).to_numpy()
        split_ids = row_ids[mask].tolist()
        if not split_ids:
            raise SplitAuditError(f"{split_name} is empty in fold {fold}")
        frame = data.iloc[split_ids].copy()
        frame.insert(0, "sample_id", split_ids)
        frame.reset_index(drop=True, inplace=True)
        if set(frame["label"].unique()) != {0, 1}:
            raise SplitAuditError(f"{split_name} is single-class in fold {fold}")
        frames[split_name] = frame

    id_sets = {name: set(frame.sample_id) for name, frame in frames.items()}
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        overlap = id_sets[left].intersection(id_sets[right])
        if overlap:
            raise SplitAuditError(
                f"{left}/{right} overlap in fold {fold}: {sorted(overlap)[:10]}"
            )
    return frames


def load_fold(
    data_dir: str | Path,
    split_dir: str | Path,
    target: str,
    seed: int,
    fold: int,
    setting: str = "mmp",
    model_name: str = "ecfp_mlp",
) -> FoldBundle:
    target = normalize_target(target)
    setting = validate_setting(setting)
    seed = int(seed)
    fold = int(fold)
    if fold not in range(1, 6):
        raise SplitAuditError("fold must be in 1..5")
    data_path = Path(data_dir) / f"{target}_mmps.csv"
    manifest_path = (
        Path(split_dir) / f"seed_{seed}" / f"{target}_fivefold_splits.csv"
    )
    if not data_path.is_file():
        raise FileNotFoundError(f"data file not found: {data_path}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"split manifest not found: {manifest_path}")

    data = pd.read_csv(data_path)
    manifest = pd.read_csv(manifest_path)
    columns = input_columns(setting)
    _require_columns(
        data,
        BASE_DATA_COLUMNS.union(MMP_INPUT_COLUMNS).union(SUB_INPUT_COLUMNS),
        data_path,
    )
    _require_columns(manifest, MANIFEST_COLUMNS, manifest_path)
    data = data.copy()
    data["label"] = _normalize_labels(data["label"], data_path)
    _validate_smiles(
        data,
        data_path,
        MMP_INPUT_COLUMNS,
    )
    _validate_smiles(
        data,
        data_path,
        SUB_INPUT_COLUMNS,
    )
    if model_name.lower() in {"gru", "lstm"}:
        for columns, characters in (
            (MMP_INPUT_COLUMNS, OFFICIAL_SMILES_CHARACTERS),
            (SUB_INPUT_COLUMNS, SUB_SMILES_CHARACTERS),
        ):
            for column in columns:
                for row_id, value in data[column].items():
                    unsupported = sorted(set(value).difference(characters))
                    if unsupported:
                        raise SplitAuditError(
                            f"{data_path} contains characters unsupported by the "
                            f"{column} tokenizer at row {row_id}: {unsupported}"
                        )
    manifest = manifest.copy()
    for column in ("molregno1", "molregno2"):
        data[column] = _strict_integers(data[column], column, data_path)
        manifest[column] = _strict_integers(
            manifest[column], column, manifest_path
        )
    manifest["random_seed"] = _strict_integers(
        manifest["random_seed"], "random_seed", manifest_path
    )
    manifest["fold"] = _strict_integers(manifest["fold"], "fold", manifest_path)
    manifest["row_id"] = _strict_integers(
        manifest["row_id"], "row_id", manifest_path
    )
    manifest["label"] = _normalize_labels(manifest["label"], manifest_path)
    fold_manifest = manifest.loc[manifest["fold"].eq(fold)].reset_index(drop=True)
    frames = _validate_fold_manifest(
        data, fold_manifest, target, seed, fold, manifest_path
    )
    warnings = _metadata_warnings(data_path, Path(split_dir), target, seed)
    audit_rows = []
    for split_name in SPLIT_NAMES:
        count = len(frames[split_name])
        num_mmp = count
        num_sub = count
        intersection = count
        audit_rows.append({
            "target": target,
            "seed": seed,
            "fold": fold,
            "split": split_name,
            "num_mmp": num_mmp,
            "num_sub": num_sub,
            "num_intersection": intersection,
            "num_mmp_only": num_mmp - intersection,
            "num_sub_only": num_sub - intersection,
            "status": (
                "passed"
                if num_mmp == num_sub == intersection
                else "failed"
            ),
        })
    return FoldBundle(
        target=target,
        seed=seed,
        fold=fold,
        train=frames["train"],
        validation=frames["validation"],
        test=frames["test"],
        audit_rows=audit_rows,
        warnings=warnings,
    )
