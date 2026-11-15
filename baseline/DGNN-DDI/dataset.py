"""CSV validation, molecular-pair datasets and stratified five-fold splits."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from torch_geometric.data import Batch
from data_preprocessing import smiles_to_graph

def parse_binary_label(value):
    if isinstance(value, (bool, np.bool_)): return int(value)
    if isinstance(value, (int, np.integer, float, np.floating)) and value in (0, 1): return int(value)
    text = str(value).strip().lower()
    if text in {"1", "true"}: return 1
    if text in {"0", "false"}: return 0
    raise ValueError(f"label must be one of 0, 1, True, False; got {value!r}")

def load_pair_frame(path, require_label=True, model_type="mmp"):
    path = Path(path)
    if not path.is_file(): raise FileNotFoundError(f"dataset not found: {path}")
    frame = pd.read_csv(path)
    molecule_columns = {"smiles1", "smiles2"} if model_type.lower() == "mmp" else {"core", "substituent1", "substituent2"}
    required = molecule_columns | ({"label"} if require_label else set())
    missing = sorted(required - set(frame.columns))
    if missing: raise ValueError(f"missing required columns: {missing}")
    if frame.empty: raise ValueError(f"dataset is empty: {path}")
    frame = frame.copy()
    if "label" in frame: frame["label"] = [parse_binary_label(v) for v in frame["label"]]
    frame["row_index"] = np.arange(len(frame), dtype=np.int64)
    return frame

@dataclass(frozen=True)
class FoldIndices:
    train_indices: np.ndarray
    validation_indices: np.ndarray
    test_indices: np.ndarray

SHARED_SPLIT_SEEDS = (0, 42, 2026)
MANIFEST_COLUMNS = {"target_name", "random_seed", "fold", "split", "row_id", "molregno1", "molregno2", "label"}

def _source_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def _audit_equal(source, manifest, column, target_name, seed, fold):
    left = source[column].astype(str).str.strip().to_numpy()
    right = manifest[column].astype(str).str.strip().to_numpy()
    mismatch = np.flatnonzero(left != right)
    if mismatch.size:
        position = int(mismatch[0]); row_id = int(manifest.iloc[position]["row_id"])
        raise ValueError(f"shared split audit failed: target={target_name}, seed={seed}, fold={fold}, "
                         f"row_id={row_id}, column={column}, source={left[position]!r}, manifest={right[position]!r}")

def load_shared_folds(data, target_name, seed, split_dir="splits", source_path=None):
    """Load and strictly audit HyCliffFlow-exported five-fold manifests."""
    if seed not in SHARED_SPLIT_SEEDS:
        raise ValueError(f"unsupported shared split seed {seed}; expected one of {SHARED_SPLIT_SEEDS}")
    if source_path is None:
        raise ValueError("source_path is required for shared split SHA-256 verification")
    seed_dir = Path(split_dir) / f"seed_{seed}"
    manifest_path = seed_dir / f"{target_name}_fivefold_splits.csv"
    metadata_path = seed_dir / "split_metadata.json"
    for path in (manifest_path, metadata_path):
        if not path.is_file():
            raise FileNotFoundError(f"shared split file not found: target={target_name}, seed={seed}, path={path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if int(metadata.get("random_seed", -1)) != seed:
        raise ValueError(f"shared split metadata seed mismatch: requested={seed}, file={metadata.get('random_seed')}, path={metadata_path}")
    target_metadata = metadata.get("targets", {}).get(target_name)
    if target_metadata is None:
        raise ValueError(f"shared split metadata has no target {target_name!r}: {metadata_path}")
    if int(target_metadata.get("source_rows", -1)) != len(data):
        raise ValueError(f"shared split source row count mismatch: target={target_name}, seed={seed}, "
                         f"data={len(data)}, metadata={target_metadata.get('source_rows')}")
    actual_hash = _source_sha256(source_path)
    expected_hash = str(target_metadata.get("source_sha256", "")).lower()
    if actual_hash.lower() != expected_hash:
        raise ValueError(f"shared split source SHA-256 mismatch: target={target_name}, seed={seed}, "
                         f"path={source_path}, expected={expected_hash}, actual={actual_hash}")
    manifest = pd.read_csv(manifest_path)
    missing = sorted(MANIFEST_COLUMNS - set(manifest.columns))
    if missing:
        raise ValueError(f"shared split manifest missing columns {missing}: target={target_name}, seed={seed}, path={manifest_path}")
    if set(manifest["target_name"].astype(str)) != {target_name}:
        raise ValueError(f"shared split target mismatch: requested={target_name}, values={sorted(manifest.target_name.astype(str).unique())}")
    if set(manifest["random_seed"].astype(int)) != {seed}:
        raise ValueError(f"shared split seed mismatch: requested={seed}, values={sorted(manifest.random_seed.unique())}")
    if set(manifest["fold"].astype(int)) != {1, 2, 3, 4, 5}:
        raise ValueError(f"shared split folds must be exactly 1..5: target={target_name}, seed={seed}")
    allowed_splits = {"train", "validation", "test"}
    if set(manifest["split"].astype(str)) != allowed_splits:
        raise ValueError(f"shared split values must be {sorted(allowed_splits)}: target={target_name}, seed={seed}")
    folds = []
    expected_rows = set(range(len(data)))
    for fold in range(1, 6):
        current = manifest[manifest["fold"].astype(int) == fold].copy()
        if len(current) != len(data) or not current["row_id"].is_unique:
            raise ValueError(f"shared split row coverage failed: target={target_name}, seed={seed}, fold={fold}, "
                             f"rows={len(current)}, unique={current.row_id.nunique()}, expected={len(data)}")
        try:
            row_ids = current["row_id"].astype(int).to_numpy()
        except (TypeError, ValueError) as exc:
            raise ValueError(f"shared split row_id is not integer: target={target_name}, seed={seed}, fold={fold}") from exc
        if set(row_ids.tolist()) != expected_rows:
            invalid = sorted(set(row_ids.tolist()).symmetric_difference(expected_rows))[:10]
            raise ValueError(f"shared split row_id coverage mismatch: target={target_name}, seed={seed}, fold={fold}, examples={invalid}")
        selected_source = data.iloc[row_ids].reset_index(drop=True)
        selected_manifest = current.reset_index(drop=True)
        for column in ("molregno1", "molregno2"):
            _audit_equal(selected_source, selected_manifest, column, target_name, seed, fold)
        source_labels = selected_source["label"].astype(int).to_numpy()
        manifest_labels = np.asarray([parse_binary_label(value) for value in selected_manifest["label"]], dtype=int)
        mismatch = np.flatnonzero(source_labels != manifest_labels)
        if mismatch.size:
            position = int(mismatch[0]); bad_row = int(row_ids[position])
            raise ValueError(f"shared split label mismatch: target={target_name}, seed={seed}, fold={fold}, row_id={bad_row}")
        groups = {}
        for split_name in ("train", "validation", "test"):
            values = current.loc[current["split"] == split_name, "row_id"].astype(int).to_numpy()
            if values.size == 0:
                raise ValueError(f"shared split is empty: target={target_name}, seed={seed}, fold={fold}, split={split_name}")
            groups[split_name] = values
        folds.append(FoldIndices(groups["train"], groups["validation"], groups["test"]))
    return folds, manifest, metadata, manifest_path, metadata_path

class MolecularPairDataset(Dataset):
    def __init__(self, frame, augment_swap=False, require_label=True, model_type="mmp"):
        self.frame, self.augment_swap, self.require_label = frame.reset_index(drop=True), augment_swap, require_label
        self.model_type = model_type.lower()
    def __len__(self): return len(self.frame) * (2 if self.augment_swap else 1)
    def __getitem__(self, index):
        swapped = self.augment_swap and index >= len(self.frame); row = self.frame.iloc[index % len(self.frame)]
        label = float(row["label"]) if self.require_label and "label" in row else float("nan")
        if self.model_type == "mmp":
            left, right = row["smiles1"], row["smiles2"]
            if swapped: left, right = right, left
            graphs = (smiles_to_graph(left), smiles_to_graph(right))
        else:
            left, right = row["substituent1"], row["substituent2"]
            if swapped: left, right = right, left
            graphs = (smiles_to_graph(row["core"]), smiles_to_graph(left), smiles_to_graph(right))
        return (*graphs, label, int(row["row_index"]))

def collate_pairs(samples):
    graph_count = len(samples[0]) - 2
    graph_batches = [Batch.from_data_list([sample[i] for sample in samples], follow_batch=["edge_index"])
                     for i in range(graph_count)]
    return (*graph_batches, torch.tensor([sample[-2] for sample in samples], dtype=torch.float32),
            torch.tensor([sample[-1] for sample in samples]))

def make_loader(frame, batch_size, shuffle=False, augment_swap=False, num_workers=0, require_label=True, generator=None, worker_init_fn=None, model_type="mmp"):
    return DataLoader(MolecularPairDataset(frame, augment_swap, require_label, model_type), batch_size=batch_size,
                      shuffle=shuffle, num_workers=num_workers, collate_fn=collate_pairs,
                      generator=generator, worker_init_fn=worker_init_fn)
