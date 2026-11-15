"""Molecular graph construction for the DGNN-DDI baseline."""
from functools import lru_cache
import numpy as np
import torch
from rdkit import Chem
from torch_geometric.data import Data

ATOM_SYMBOLS = ["B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "As", "Se", "Br", "Te", "I", "At", "other"]
HYBRIDIZATIONS = [Chem.rdchem.HybridizationType.SP, Chem.rdchem.HybridizationType.SP2,
                  Chem.rdchem.HybridizationType.SP3, Chem.rdchem.HybridizationType.SP3D,
                  Chem.rdchem.HybridizationType.SP3D2, "other"]

def _one_hot_unknown(value, choices):
    value = value if value in choices else choices[-1]
    return [value == choice for choice in choices]

def atom_features(atom):
    values = (_one_hot_unknown(atom.GetSymbol(), ATOM_SYMBOLS)
              + _one_hot_unknown(atom.GetDegree(), list(range(11)) + ["other"])
              + _one_hot_unknown(atom.GetImplicitValence(), list(range(7)) + ["other"])
              + [atom.GetFormalCharge(), atom.GetNumRadicalElectrons()]
              + _one_hot_unknown(atom.GetHybridization(), HYBRIDIZATIONS)
              + [atom.GetIsAromatic()]
              + _one_hot_unknown(atom.GetTotalNumHs(), list(range(5)) + ["other"]))
    return torch.tensor(np.asarray(values, dtype=np.float32))

def bond_features(bond):
    kind = bond.GetBondType()
    return torch.tensor([kind == Chem.rdchem.BondType.SINGLE, kind == Chem.rdchem.BondType.DOUBLE,
                         kind == Chem.rdchem.BondType.TRIPLE, kind == Chem.rdchem.BondType.AROMATIC,
                         bond.GetIsConjugated(), bond.IsInRing()], dtype=torch.float32)

class MoleculeData(Data):
    def __inc__(self, key, value, *args, **kwargs):
        if key == "line_graph_edge_index":
            return int(self.edge_index.size(1))
        return super().__inc__(key, value, *args, **kwargs)

def directed_line_graph(edge_index):
    if edge_index.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long)
    src, dst = edge_index
    return (dst[:, None].eq(src[None, :]) & ~src[:, None].eq(dst[None, :])).nonzero(as_tuple=False).t().contiguous()

def canonicalize_smiles(smiles):
    text = str(smiles).strip()
    mol = Chem.MolFromSmiles(text)
    if mol is None:
        raise ValueError(f"invalid SMILES: {smiles!r}")
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)

@lru_cache(maxsize=None)
def _cached_graph(canonical_smiles):
    mol = Chem.MolFromSmiles(canonical_smiles)
    x = torch.stack([atom_features(atom) for atom in mol.GetAtoms()])
    edges, attrs = [], []
    for bond in mol.GetBonds():
        u, v, feat = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), bond_features(bond)
        edges.extend([(u, v), (v, u)]); attrs.extend([feat, feat.clone()])
    edge_index = (torch.tensor(edges, dtype=torch.long).t().contiguous() if edges
                  else torch.empty((2, 0), dtype=torch.long))
    edge_attr = torch.stack(attrs) if attrs else torch.empty((0, 6), dtype=torch.float32)
    return MoleculeData(x=x, edge_index=edge_index, edge_attr=edge_attr,
                        line_graph_edge_index=directed_line_graph(edge_index), canonical_smiles=canonical_smiles)

def smiles_to_graph(smiles):
    return _cached_graph(canonicalize_smiles(smiles)).clone()

NODE_FEATURE_DIM = len(ATOM_SYMBOLS) + 12 + 8 + 2 + len(HYBRIDIZATIONS) + 1 + 6
EDGE_FEATURE_DIM = 6
