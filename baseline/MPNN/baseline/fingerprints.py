from __future__ import annotations

from dataclasses import dataclass
import re

import numpy as np


@dataclass(frozen=True)
class MorganConfig:
    radius: int = 2
    n_bits: int = 2048
    use_chirality: bool = True

    def __post_init__(self) -> None:
        if self.radius < 0:
            raise ValueError("Morgan radius must be non-negative")
        if self.n_bits < 1:
            raise ValueError("Morgan n_bits must be positive")


def normalize_attachment_smiles(smiles: str) -> str:
    return re.sub(r"R\d", "*", str(smiles)).replace("[*]", "*")


def morgan_fingerprint(smiles: str, config: MorganConfig) -> np.ndarray:
    try:
        from rdkit import Chem, DataStructs
        from rdkit.Chem import AllChem
    except ModuleNotFoundError as error:
        raise RuntimeError("RDKit is required for Morgan fingerprints") from error

    normalized = normalize_attachment_smiles(smiles)
    molecule = Chem.MolFromSmiles(normalized)
    if molecule is None:
        raise ValueError(f"RDKit could not parse SMILES: {smiles}")
    bit_vector = AllChem.GetMorganFingerprintAsBitVect(
        molecule,
        int(config.radius),
        nBits=int(config.n_bits),
        useChirality=bool(config.use_chirality),
    )
    output = np.zeros((int(config.n_bits),), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(bit_vector, output)
    return output
