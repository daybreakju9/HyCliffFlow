import dgl
import torch
import numpy as np
from rdkit import Chem

from utils.geometry import load_cached_coordinates


def one_of_k_encoding(x, allowable_set):
    if x not in allowable_set:
        x = allowable_set[-1]
    return list(map(lambda s: x == s, allowable_set))


def atom_features(atom):
    return one_of_k_encoding(atom.GetSymbol(),
                             ['Br', 'C', 'Cl', 'F', 'H', 'I', 'N', 'O', 'P', 'S', 'B', 'Unknown']) \
           + one_of_k_encoding(atom.GetDegree(), list(range(7))) \
           + one_of_k_encoding(atom.GetImplicitValence(), list(range(7))) \
           + one_of_k_encoding(atom.GetHybridization(), [
            Chem.rdchem.HybridizationType.SP, Chem.rdchem.HybridizationType.SP2,
            Chem.rdchem.HybridizationType.SP3, Chem.rdchem.HybridizationType.SP3D, Chem.rdchem.HybridizationType.SP3D2]) \
           + [atom.GetIsAromatic()]


def bond_features(bond):
    bt = bond.GetBondType()
    return np.array([bt == Chem.rdchem.BondType.SINGLE,
                     bt == Chem.rdchem.BondType.DOUBLE,
                     bt == Chem.rdchem.BondType.TRIPLE,
                     bt == Chem.rdchem.BondType.AROMATIC,
                     bond.GetIsConjugated(),
                     bond.IsInRing()], dtype=np.float)


def create_graph(smiles, args, fragment_type='molecule', load_3d=True):

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    coords = None
    if load_3d:
        coords = load_cached_coordinates(smiles, fragment_type, args)
        if coords.shape[0] != mol.GetNumAtoms():
            raise ValueError(
                f"Cached coordinate atom count mismatch for {fragment_type} {smiles}: "
                f"{coords.shape[0]} coords vs {mol.GetNumAtoms()} atoms"
            )

    # Extract atom features (node features)
    atoms = mol.GetAtoms()
    atom_tensor = np.zeros((len(atoms), 32), dtype=np.float32)
    for atoms_ix, atom in enumerate(atoms):
        atom_tensor[atoms_ix, :] = atom_features(atom)
    atom_tensor = torch.from_numpy(atom_tensor).float()
    pos_tensor = torch.from_numpy(coords).float() if coords is not None else None

    # Only connectivity is consumed by the current GCN/GCP encoders. Keeping
    # unused bond features on every graph needlessly multiplies dataset memory.
    bonds = mol.GetBonds()
    bond_pairs = []
    for bond in bonds:
        begin_idx = bond.GetBeginAtom().GetIdx()
        end_idx = bond.GetEndAtom().GetIdx()
        bond_pairs.append((begin_idx, end_idx))
        bond_pairs.append((end_idx, begin_idx))

    bond_pairs.sort()

    bond_idx1 = [pair[0] for pair in bond_pairs]
    bond_idx2 = [pair[1] for pair in bond_pairs]

    # Individual graphs remain on CPU. Only a collated batch is transferred to
    # the configured training device inside utils.util.predict.
    G = dgl.DGLGraph()

    # Add N nodes
    G.add_nodes(len(atom_tensor))
    # Add edges
    G.add_edges(bond_idx1, bond_idx2)

    # Add node features
    G.ndata['x'] = atom_tensor
    if pos_tensor is not None:
        G.ndata['pos'] = pos_tensor

    return G
