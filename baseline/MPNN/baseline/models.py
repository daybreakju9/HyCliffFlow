from __future__ import annotations

from dataclasses import dataclass
import random

import numpy as np
import torch
from torch import nn


MODEL_NAMES = (
    "fcnn",
    "fcnn_sep",
    "mpnn",
    "mpnn_sep",
    "fcnn_mmp",
    "fcnn_sub",
    "mpnn_mmp",
    "mpnn_sub",
)
DISPLAY_NAMES = {
    "fcnn": "FCNN",
    "fcnn_sep": "FCNN_sep",
    "mpnn": "MPNN",
    "mpnn_sep": "MPNN_sep",
    "fcnn_mmp": "FCNN-MMP",
    "fcnn_sub": "FCNN-SUB",
    "mpnn_mmp": "MPNN-MMP",
    "mpnn_sub": "MPNN-SUB",
}
UNAVAILABLE_REASONS = {
    "fcnn": "official OEChem fingerprint preprocessing is not provided",
    "fcnn_sep": "official OEChem fingerprint preprocessing is not provided",
    "mpnn": "official CGR generation script is not provided",
}


class RepresentationUnavailableError(RuntimeError):
    """Raised when the paper's original input representation cannot be built."""


def normalize_model_name(model_name: str) -> str:
    normalized = model_name.strip().lower().replace("-", "_")
    if normalized not in MODEL_NAMES:
        raise ValueError(f"unknown model {model_name!r}; choose from {', '.join(MODEL_NAMES)}")
    return normalized


def require_available_model(model_name: str) -> str:
    normalized = normalize_model_name(model_name)
    if normalized in UNAVAILABLE_REASONS:
        raise RepresentationUnavailableError(
            f"{DISPLAY_NAMES[normalized]}: representation unavailable; "
            f"{UNAVAILABLE_REASONS[normalized]}. No compatibility representation will be substituted."
        )
    return normalized


@dataclass(frozen=True)
class MPNNSepConfig:
    dim: int
    conv_num: int
    dropout: float
    dnn_layers: int
    cuda: bool
    agg_depth: int = 1

    def __post_init__(self):
        if self.dim <= 0:
            raise ValueError("dim must be positive")
        if self.conv_num <= 0:
            raise ValueError("conv_num must be positive")
        if self.dnn_layers < 2:
            raise ValueError("dnn_layers must be at least 2")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")


class OfficialFullyConnectedClassifier(nn.Module):
    """Classifier layout copied from MPNN_sep_DataLeakage.DeepNeuralNetwork."""

    def __init__(self, node_list: list[int], dropout: float, random_seed: int = 0):
        super().__init__()
        torch.manual_seed(random_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(random_seed)
        random.seed(random_seed)
        np.random.seed(random_seed)

        layers: list[nn.Module] = [nn.Linear(node_list[0], node_list[1], bias=True)]
        activation = nn.ReLU()
        dropout_layer = nn.Dropout(p=dropout)
        for index in range(len(node_list) - 2):
            layers.extend(
                [
                    activation,
                    dropout_layer,
                    nn.Linear(node_list[index + 1], node_list[index + 2], bias=True),
                ]
            )
        self.W = nn.Sequential(*nn.ModuleList(layers))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.W(inputs)


def official_classifier_nodes(total_dim: int, layer_count: int) -> list[int]:
    gradient = int(total_dim / layer_count)
    return [int(total_dim - gradient * index) for index in range(layer_count)] + [1]


class OfficialSeparatedMPNN(nn.Module):
    """Official three-encoder MPNN_sep composition around the unchanged MPNEncoder."""

    def __init__(self, config: MPNNSepConfig):
        super().__init__()
        try:
            from BaseFunctions_NN import MPNEncoder
        except ModuleNotFoundError as error:
            if error.name == "rdkit":
                raise RuntimeError("RDKit is required to construct MPNN_sep") from error
            raise

        encoder_args = {
            "dim": int(config.dim),
            "ConvNum": int(config.conv_num),
            "agg_depth": int(config.agg_depth),
            "cuda": bool(config.cuda),
        }
        self.core_encoder = MPNEncoder(encoder_args.copy())
        self.sub1_encoder = MPNEncoder(encoder_args.copy())
        self.sub2_encoder = MPNEncoder(encoder_args.copy())
        total_dim = int(config.dim) * 3
        self.classifier = OfficialFullyConnectedClassifier(
            official_classifier_nodes(total_dim, int(config.dnn_layers)),
            dropout=float(config.dropout),
        )

    def forward(self, core_graph, sub1_graph, sub2_graph) -> torch.Tensor:
        core_vector = self.core_encoder(core_graph)
        sub1_vector = self.sub1_encoder(sub1_graph)
        sub2_vector = self.sub2_encoder(sub2_graph)
        combined = torch.cat((core_vector, sub1_vector, sub2_vector), dim=1)
        return self.classifier(combined)
