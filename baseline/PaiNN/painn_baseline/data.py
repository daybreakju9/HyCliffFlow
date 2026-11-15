"""Fixed-split data contracts and conformer-backed pair data utilities."""

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


VALID_SPLIT_NAMES = ("train", "validation", "test")
SUB_COLUMNS = ("core", "substituent1", "substituent2")


class DataContractError(ValueError):
    """Raised when source data, split manifests, or conformers disagree."""


class ConformerError(DataContractError):
    """Raised when a cached conformer is missing, ambiguous, or invalid."""


@dataclass(frozen=True)
class MoleculeRecord:
    atomic_numbers: np.ndarray
    positions: np.ndarray
    smiles: str
    cache_path: str


def _rdkit_molecule(smiles):
    try:
        from rdkit import Chem
    except ImportError as exc:
        raise ConformerError(
            "RDKit is required to resolve atomic numbers. Run this baseline in "
            "the server environment defined by requirements.yml."
        ) from exc
    molecule = Chem.MolFromSmiles(str(smiles))
    if molecule is None:
        raise ConformerError("RDKit could not parse smiles={}".format(smiles))
    return molecule


def rdkit_atomic_numbers(smiles):
    return [atom.GetAtomicNum() for atom in _rdkit_molecule(smiles).GetAtoms()]


def canonicalize_smiles(smiles):
    try:
        from rdkit import Chem
    except ImportError as exc:
        raise ConformerError(
            "RDKit is required to canonicalize an unmatched SMILES. Run in the "
            "server environment defined by requirements.yml."
        ) from exc
    molecule = _rdkit_molecule(smiles)
    return Chem.MolToSmiles(molecule, canonical=True)


class ConformerIndex:
    """Metadata-only index over the existing immutable NPZ conformer cache."""

    def __init__(self, aliases, metadata_by_path):
        self._aliases = dict(aliases)
        self._metadata_by_path = dict(metadata_by_path)
        self._loaded = {}

    @classmethod
    def from_directory(cls, directory):
        directory = Path(directory)
        if not directory.is_dir():
            raise ConformerError("conformer cache directory does not exist: {}".format(directory))
        return cls.from_records(sorted(directory.glob("*.npz")))

    @classmethod
    def from_records(cls, paths):
        aliases = {}
        metadata_by_path = {}
        for raw_path in paths:
            path = Path(raw_path).resolve()
            try:
                with np.load(str(path), allow_pickle=False) as archive:
                    metadata = json.loads(archive["metadata"].item())
            except (OSError, KeyError, ValueError, json.JSONDecodeError) as exc:
                raise ConformerError("cannot read conformer metadata at {}: {}".format(path, exc)) from exc
            metadata_by_path[str(path)] = metadata
            for key in ("original_smiles", "canonical_smiles"):
                alias = metadata.get(key)
                if not alias:
                    continue
                previous = aliases.get(str(alias))
                if previous is not None and previous != str(path):
                    raise ConformerError(
                        "ambiguous conformer alias {!r}: {} and {}".format(alias, previous, path)
                    )
                aliases[str(alias)] = str(path)
        return cls(aliases, metadata_by_path)

    def __len__(self):
        return len(self._metadata_by_path)

    def contains_exact(self, smiles):
        return str(smiles) in self._aliases

    def has_conformer(self, smiles):
        path = self._resolve_path(smiles)
        return path is not None and bool(self._metadata_by_path[path].get("success"))

    def _resolve_path(self, smiles):
        path = self._aliases.get(str(smiles))
        if path is not None:
            return path
        canonical = canonicalize_smiles(smiles)
        return self._aliases.get(canonical)

    def load(self, smiles, dataset, row_id, atomic_number_resolver=None, *, cached_atom_order=False):
        context = "dataset={} row_id={} smiles={}".format(dataset, row_id, smiles)
        resolver = atomic_number_resolver or rdkit_atomic_numbers
        cache_key = (str(smiles), id(resolver), cached_atom_order)
        cached = self._loaded.get(cache_key)
        if cached is not None:
            return cached
        try:
            path = self._resolve_path(smiles)
        except ConformerError as exc:
            raise ConformerError("unable to resolve conformer for {}: {}".format(context, exc)) from exc
        if path is None:
            raise ConformerError("missing conformer for {}".format(context))
        metadata = self._metadata_by_path[path]
        if not bool(metadata.get("success")):
            raise ConformerError(
                "cached conformer reports failure for {} cache_path={} message={}".format(
                    context, path, metadata.get("message", "")
                )
            )
        try:
            with np.load(path, allow_pickle=False) as archive:
                coordinates = np.asarray(archive["coords_3d"], dtype=np.float32)
        except (OSError, KeyError, ValueError) as exc:
            raise ConformerError("cannot read coordinates for {} cache_path={}: {}".format(context, path, exc)) from exc
        if coordinates.ndim != 2 or coordinates.shape[1] != 3 or coordinates.shape[0] == 0:
            raise ConformerError(
                "invalid coordinate shape for {} cache_path={}: {}".format(context, path, coordinates.shape)
            )
        if not np.isfinite(coordinates).all():
            raise ConformerError("coordinates contain NaN or Inf for {} cache_path={}".format(context, path))

        atom_smiles = smiles
        if cached_atom_order:
            # The cache stores coordinates in the successful RDKit input order.
            # Canonical aliases and the no-stereo fallback can reorder atoms.
            atom_smiles = metadata.get("original_smiles") or smiles
            for attempt in reversed(metadata.get("attempt_logs", [])):
                if attempt.get("status") == 0:
                    atom_smiles = attempt["variant_smiles"]
                    break
        atomic_numbers = np.asarray(resolver(atom_smiles), dtype=np.int64)
        metadata_atoms = metadata.get("num_atoms")
        counts = (len(atomic_numbers), int(coordinates.shape[0]), int(metadata_atoms))
        if counts[0] == 0 or len(set(counts)) != 1:
            raise ConformerError(
                "atom count mismatch for {} cache_path={}: rdkit={} coords={} metadata={}".format(
                    context, path, counts[0], counts[1], counts[2]
                )
            )
        record = MoleculeRecord(
            atomic_numbers=atomic_numbers,
            positions=coordinates,
            smiles=str(smiles),
            cache_path=path,
        )
        self._loaded[cache_key] = record
        return record


class PairDataset:
    """A fixed list of source rows backed by the shared full-molecule cache."""

    def __init__(
        self,
        source_rows,
        row_ids,
        dataset,
        conformer_index,
        atomic_number_resolver=None,
    ):
        self.source_rows = source_rows
        self.row_ids = [int(row_id) for row_id in row_ids]
        self.dataset = str(dataset)
        self.conformer_index = conformer_index
        self.atomic_number_resolver = atomic_number_resolver
        for row_id in self.row_ids:
            if row_id < 0 or row_id >= len(self.source_rows):
                raise DataContractError("row_id {} is outside source data".format(row_id))

    def __len__(self):
        return len(self.row_ids)

    def __getitem__(self, index):
        row_id = self.row_ids[index]
        row = self.source_rows[row_id]
        return {
            **self._inputs(row, row_id),
            "label": normalize_label(row["label"]),
            "row_id": row_id,
            "sample_id": row_id,
            "pair_id": "{}:{}".format(row["molregno1"], row["molregno2"]),
        }

    def _inputs(self, row, row_id):
        return {
            key: self.conformer_index.load(
                row[column], self.dataset, row_id, self.atomic_number_resolver
            )
            for key, column in (("molecule1", "smiles1"), ("molecule2", "smiles2"))
        }


class SubPairDataset(PairDataset):
    """The same fixed rows, represented as a bonded core and two 3D fragments."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._cores = {}

    def _inputs(self, row, row_id):
        if any(not (row.get(column) or "").strip() for column in SUB_COLUMNS):
            raise DataContractError(
                "{} row_id={} requires nonempty {}".format(self.dataset, row_id, SUB_COLUMNS)
            )
        smiles = row["core"]
        if smiles not in self._cores:
            molecule = _rdkit_molecule(smiles)
            numbers = [atom.GetAtomicNum() for atom in molecule.GetAtoms()]
            edges = []
            for bond in molecule.GetBonds():
                i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
                edges.extend(((i, j), (j, i)))
            self._cores[smiles] = (numbers, edges)
        return {
            "core": self._cores[smiles],
            **{
                key: self.conformer_index.load(
                    row[column], self.dataset, row_id, self.atomic_number_resolver,
                    cached_atom_order=True,
                )
                for key, column in (("sub1", "substituent1"), ("sub2", "substituent2"))
            },
        }


def normalize_label(value):
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)) and float(value) in (0.0, 1.0):
        return int(value)
    normalized = str(value).strip().lower()
    if normalized in ("0", "0.0", "false"):
        return 0
    if normalized in ("1", "1.0", "true"):
        return 1
    raise DataContractError("unsupported label value {!r}; expected 0/1 or False/True".format(value))


def load_source_rows(path, *, require_sub=False):
    path = Path(path)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"molregno1", "molregno2", "smiles1", "smiles2", "label"}
    if require_sub:
        required.update(SUB_COLUMNS)
    columns = set(rows[0]) if rows else set()
    missing = required - columns
    if missing:
        raise DataContractError("source file {} is missing columns: {}".format(path, sorted(missing)))
    normalized_rows = []
    for row_id, row in enumerate(rows):
        if require_sub and any(not (row[column] or "").strip() for column in SUB_COLUMNS):
            raise DataContractError("{} row_id={} requires nonempty {}".format(path, row_id, SUB_COLUMNS))
        record = dict(row)
        record["label"] = normalize_label(record["label"])
        record["row_id"] = row_id
        normalized_rows.append(record)
    return normalized_rows


def load_split_manifest(path):
    path = Path(path)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {
        "target_name", "random_seed", "fold", "split", "row_id",
        "molregno1", "molregno2", "label",
    }
    columns = set(rows[0]) if rows else set()
    missing = required - columns
    if missing:
        raise DataContractError("split manifest {} is missing columns: {}".format(path, sorted(missing)))
    normalized_rows = []
    for row in rows:
        record = dict(row)
        try:
            record["random_seed"] = int(record["random_seed"])
            record["fold"] = int(record["fold"])
            record["row_id"] = int(record["row_id"])
            record["label"] = normalize_label(record["label"])
        except (TypeError, ValueError) as exc:
            raise DataContractError("invalid typed value in split manifest {}: {}".format(path, exc)) from exc
        normalized_rows.append(record)
    return normalized_rows


def _row_matches(source, manifest):
    return (
        str(source["molregno1"]) == str(manifest["molregno1"])
        and str(source["molregno2"]) == str(manifest["molregno2"])
        and normalize_label(source["label"]) == normalize_label(manifest["label"])
    )


def validate_manifest(source_rows, manifest_rows, dataset, seed, required_folds=(1, 2, 3, 4, 5)):
    errors = []
    for position, row in enumerate(manifest_rows):
        if row["target_name"] != dataset:
            errors.append("manifest row {} target_name mismatch".format(position))
            continue
        if int(row["random_seed"]) != int(seed):
            errors.append("manifest row {} random_seed mismatch".format(position))
            continue
        row_id = int(row["row_id"])
        if row_id < 0 or row_id >= len(source_rows):
            errors.append("manifest row {} has out-of-range row_id {}".format(position, row_id))
            continue
        if row["split"] not in VALID_SPLIT_NAMES:
            errors.append("manifest row {} has invalid split {!r}".format(position, row["split"]))
            continue
        if not _row_matches(source_rows[row_id], row):
            errors.append("manifest row {} row contract mismatch for source row {}".format(position, row_id))

    if errors:
        raise DataContractError("row contract validation failed: {}".format("; ".join(errors[:10])))

    fold_report = {}
    expected_ids = set(range(len(source_rows)))
    for fold in required_folds:
        fold_rows = [row for row in manifest_rows if int(row["fold"]) == int(fold)]
        by_split = {
            name: [int(row["row_id"]) for row in fold_rows if row["split"] == name]
            for name in VALID_SPLIT_NAMES
        }
        all_ids = [row_id for name in VALID_SPLIT_NAMES for row_id in by_split[name]]
        duplicates = len(all_ids) - len(set(all_ids))
        complete = set(all_ids) == expected_ids and duplicates == 0
        if not complete:
            raise DataContractError(
                "fold {} does not provide a disjoint complete source-row partition".format(fold)
            )
        fold_report[int(fold)] = {
            "counts": {name: len(by_split[name]) for name in VALID_SPLIT_NAMES},
            "complete": complete,
            "duplicates": duplicates,
            "hashes": {name: split_hash(by_split[name]) for name in VALID_SPLIT_NAMES},
        }

    unexpected_folds = sorted(set(int(row["fold"]) for row in manifest_rows) - set(required_folds))
    if unexpected_folds:
        raise DataContractError("manifest has unexpected folds: {}".format(unexpected_folds))
    return {"row_contract_errors": [], "folds": fold_report}


def split_row_ids(manifest_rows, fold, split_name):
    if split_name not in VALID_SPLIT_NAMES:
        raise DataContractError("invalid split name {!r}".format(split_name))
    return [
        int(row["row_id"])
        for row in manifest_rows
        if int(row["fold"]) == int(fold) and row["split"] == split_name
    ]


def split_hash(row_ids):
    payload = json.dumps([int(row_id) for row_id in row_ids], separators=(",", ":"))
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _collate_molecules(molecules, cutoff):
    import torch

    from painn_baseline.neighborlist import radius_graph

    atomic_numbers = []
    positions = []
    molecule_indices = []
    atom_counts = []
    center_indices = []
    neighbor_indices = []
    relative_vectors = []
    atom_offset = 0

    for molecule_index, molecule in enumerate(molecules):
        z = torch.as_tensor(molecule.atomic_numbers, dtype=torch.long)
        r = torch.as_tensor(molecule.positions, dtype=torch.float32)
        if z.ndim != 1 or r.shape != (z.shape[0], 3):
            raise DataContractError(
                "invalid molecule tensor shapes for smiles={}: Z={} R={}".format(
                    molecule.smiles, tuple(z.shape), tuple(r.shape)
                )
            )
        idx_i, idx_j, rij = radius_graph(r, cutoff)
        atomic_numbers.append(z)
        positions.append(r)
        molecule_indices.append(torch.full((z.shape[0],), molecule_index, dtype=torch.long))
        atom_counts.append(int(z.shape[0]))
        center_indices.append(idx_i + atom_offset)
        neighbor_indices.append(idx_j + atom_offset)
        relative_vectors.append(rij)
        atom_offset += int(z.shape[0])

    if not molecules:
        raise DataContractError("cannot collate an empty molecule batch")
    return {
        "Z": torch.cat(atomic_numbers, dim=0),
        "R": torch.cat(positions, dim=0),
        "idx_m": torch.cat(molecule_indices, dim=0),
        "n_atoms": torch.as_tensor(atom_counts, dtype=torch.long),
        "idx_i": torch.cat(center_indices, dim=0),
        "idx_j": torch.cat(neighbor_indices, dim=0),
        "Rij": torch.cat(relative_vectors, dim=0),
    }


def _collate_cores(cores):
    import torch

    numbers, edges, indices, counts = [], [], [], []
    for graph_index, (z, bonds) in enumerate(cores):
        offset = len(numbers)
        numbers.extend(z)
        edges.extend((i + offset, j + offset) for i, j in bonds)
        edges.extend((offset + i, offset + i) for i in range(len(z)))
        indices.extend([graph_index] * len(z))
        counts.append(len(z))
    return {
        "Z": torch.tensor(numbers, dtype=torch.long),
        "edge_index": torch.tensor(edges, dtype=torch.long).t().contiguous(),
        "idx_m": torch.tensor(indices, dtype=torch.long),
        "n_atoms": torch.tensor(counts, dtype=torch.long),
    }


def collate_pairs(records, cutoff):
    """Collate each PaiNN side independently, and the bonded core for SUB."""
    import torch

    if not records:
        raise DataContractError("cannot collate an empty pair batch")
    keys = ("sub1", "sub2") if "core" in records[0] else ("molecule1", "molecule2")
    batch = {
        **{key: _collate_molecules([record[key] for record in records], cutoff) for key in keys},
        "labels": torch.as_tensor([record["label"] for record in records], dtype=torch.float32),
        "row_ids": [int(record["row_id"]) for record in records],
        "sample_ids": [record["sample_id"] for record in records],
        "pair_ids": [record["pair_id"] for record in records],
    }
    if "core" in records[0]:
        batch["core"] = _collate_cores([record["core"] for record in records])
    return batch

