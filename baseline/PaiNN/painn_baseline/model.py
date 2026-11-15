"""PaiNN classifiers for whole-molecule pairs and core/substituent triples."""

import torch
import torch.nn as nn

from painn_baseline.upstream import CosineCutoff, GaussianRBF, PaiNN, scatter_add
from painn_baseline.config import model_variant


def mean_pool(atom_features, molecule_index, atom_counts):
    if atom_features.ndim != 2:
        raise ValueError("atom_features must have shape [num_atoms, features]")
    if molecule_index.ndim != 1 or molecule_index.shape[0] != atom_features.shape[0]:
        raise ValueError("idx_m must identify every atom")
    if atom_counts.ndim != 1 or atom_counts.numel() == 0:
        raise ValueError("n_atoms must contain one positive count per molecule")
    if torch.any(atom_counts <= 0):
        raise ValueError("mean pooling does not accept zero-atom molecules")
    pooled = scatter_add(atom_features, molecule_index, dim_size=atom_counts.shape[0])
    return pooled / atom_counts.to(dtype=atom_features.dtype, device=atom_features.device).unsqueeze(-1)


def symmetric_fusion(z1, z2):
    if z1.shape != z2.shape:
        raise ValueError("pair embeddings must have identical shapes")
    return torch.cat((z1 + z2, torch.abs(z1 - z2), z1 * z2), dim=-1)


class PaiNNMoleculeEncoder(nn.Module):
    def __init__(
        self,
        n_atom_basis=128,
        n_interactions=3,
        n_rbf=20,
        cutoff=5.0,
        shared_interactions=False,
        shared_filters=False,
    ):
        super(PaiNNMoleculeEncoder, self).__init__()
        self.n_atom_basis = int(n_atom_basis)
        self.cutoff = float(cutoff)
        self.painn = PaiNN(
            n_atom_basis=self.n_atom_basis,
            n_interactions=int(n_interactions),
            radial_basis=GaussianRBF(n_rbf=int(n_rbf), cutoff=self.cutoff),
            cutoff_fn=CosineCutoff(self.cutoff),
            shared_interactions=bool(shared_interactions),
            shared_filters=bool(shared_filters),
        )

    def forward(self, molecule_batch):
        required = {"Z", "Rij", "idx_i", "idx_j", "idx_m", "n_atoms"}
        missing = required - set(molecule_batch)
        if missing:
            raise KeyError("molecule batch is missing keys: {}".format(sorted(missing)))
        output = self.painn(dict(molecule_batch))
        return mean_pool(
            output["scalar_representation"],
            molecule_batch["idx_m"],
            molecule_batch["n_atoms"],
        )


class PaiNNPairClassifier(nn.Module):
    def __init__(
        self,
        n_atom_basis=128,
        n_interactions=3,
        n_rbf=20,
        cutoff=5.0,
        shared_interactions=False,
        shared_filters=False,
        classifier_hidden=(128, 64),
        dropout=0.2,
    ):
        super(PaiNNPairClassifier, self).__init__()
        self.encoder = PaiNNMoleculeEncoder(
            n_atom_basis=n_atom_basis,
            n_interactions=n_interactions,
            n_rbf=n_rbf,
            cutoff=cutoff,
            shared_interactions=shared_interactions,
            shared_filters=shared_filters,
        )
        hidden = tuple(int(value) for value in classifier_hidden)
        if len(hidden) != 2 or min(hidden) <= 0:
            raise ValueError("classifier_hidden must contain two positive dimensions")
        if hidden[0] != int(n_atom_basis) or hidden[1] * 2 != hidden[0]:
            raise ValueError("classifier_hidden must be [H, H/2] for the fixed baseline")
        self.classifier = nn.Sequential(
            nn.Linear(3 * int(n_atom_basis), hidden[0]),
            nn.SiLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden[0], hidden[1]),
            nn.SiLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden[1], 1),
        )

    def forward(self, molecule1, molecule2):
        z1 = self.encoder(molecule1)
        z2 = self.encoder(molecule2)
        pair = symmetric_fusion(z1, z2)
        return self.classifier(pair).squeeze(-1)


class CoreGCN(nn.Module):
    """Two normalized GCN layers over the 2D bond graph, with mean pooling."""

    def __init__(self, hidden):
        super().__init__()
        self.embedding = nn.Embedding(119, hidden)
        self.layers = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(2)])
        self.activation = nn.SiLU()

    def forward(self, core):
        x = self.embedding(core["Z"])
        source, target = core["edge_index"]
        degree = torch.bincount(target, minlength=x.shape[0]).to(dtype=x.dtype)
        inv_sqrt = degree.rsqrt()
        weights = (inv_sqrt[source] * inv_sqrt[target]).unsqueeze(-1)
        for layer in self.layers:
            messages = x[source] * weights.to(dtype=x.dtype)
            x = self.activation(layer(scatter_add(messages, target, dim_size=x.shape[0])))
        return mean_pool(x, core["idx_m"], core["n_atoms"])


class PaiNNSubClassifier(PaiNNPairClassifier):
    """Concatenate the GCN core and both shared-encoder PaiNN embeddings."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.core_encoder = CoreGCN(self.encoder.n_atom_basis)

    def forward(self, core, sub1, sub2):
        features = torch.cat(
            (self.core_encoder(core), self.encoder(sub1), self.encoder(sub2)), dim=-1
        )
        return self.classifier(features).squeeze(-1)


def build_model(config):
    model = config["model"]
    if model.get("pretrained") is not False:
        raise ValueError("pretrained weights are forbidden for the main PaiNN baseline")
    classifier = PaiNNSubClassifier if model_variant(config) == "sub" else PaiNNPairClassifier
    return classifier(
        n_atom_basis=model["n_atom_basis"],
        n_interactions=model["n_interactions"],
        n_rbf=model["n_rbf"],
        cutoff=model["cutoff"],
        shared_interactions=model["shared_interactions"],
        shared_filters=model["shared_filters"],
        classifier_hidden=model["classifier_hidden"],
        dropout=model["dropout"],
    )


def trainable_parameter_count(model):
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def move_molecule_batch(molecule_batch, device):
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in molecule_batch.items()
    }


def model_inputs(batch, device):
    keys = ("core", "sub1", "sub2") if "core" in batch else ("molecule1", "molecule2")
    return tuple(move_molecule_batch(batch[key], device) for key in keys)
