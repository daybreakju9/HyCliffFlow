from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch


class FingerprintError(ValueError):
    """Raised when a molecular string cannot be converted to an ECFP."""


def morgan_fingerprint(
    smiles: str, radius: int = 2, n_bits: int = 1024
) -> torch.Tensor:
    try:
        from rdkit import Chem, DataStructs
        from rdkit.Chem import AllChem
    except ImportError as error:
        raise RuntimeError(
            "RDKit is required for ECFP features; install it with "
            "`conda install -c conda-forge rdkit`."
        ) from error

    text = str(smiles)
    molecule = Chem.MolFromSmiles(text)
    if molecule is None:
        raise FingerprintError(f"invalid SMILES for Morgan fingerprint: {text!r}")

    bit_vector = AllChem.GetMorganFingerprintAsBitVect(
        molecule, int(radius), nBits=int(n_bits)
    )
    array = np.zeros((int(n_bits),), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(bit_vector, array)
    return torch.from_numpy(array)


def pair_fingerprint(
    values: Sequence[str],
    setting: str,
    radius: int = 2,
    n_bits: int = 1024,
) -> torch.Tensor:
    normalized = str(setting).strip().lower()
    expected = 2 if normalized == "mmp" else 3 if normalized == "sub" else None
    if expected is None:
        raise ValueError("unknown setting; choose one of: mmp, sub")
    if len(values) != expected:
        raise ValueError(f"{normalized} requires {expected} molecular strings")

    fingerprints = [
        morgan_fingerprint(value, radius=radius, n_bits=n_bits) for value in values
    ]
    if normalized == "mmp":
        parts = fingerprints
    else:
        core, substituent1, substituent2 = fingerprints
        parts = (core + substituent1, core + substituent2)
    return torch.cat(tuple(parts), dim=0).to(dtype=torch.float32)

