from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from baseline.fusion import fuse_mmp, fuse_sub


class MatchedClassifier(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: tuple[int, ...], dropout: float):
        super().__init__()
        widths = (int(input_dim), *(int(value) for value in hidden_dims), 1)
        layers: list[nn.Module] = []
        for index in range(len(widths) - 1):
            layers.append(nn.Linear(widths[index], widths[index + 1]))
            if index < len(widths) - 2:
                layers.extend((nn.ReLU(), nn.Dropout(float(dropout))))
        self.network = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)


class FCNNMMP(nn.Module):
    def __init__(self, fingerprint_dim: int, hidden_dims: tuple[int, ...], dropout: float):
        super().__init__()
        self.classifier = MatchedClassifier(3 * int(fingerprint_dim), hidden_dims, dropout)

    def forward(self, first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        return self.classifier(fuse_mmp(first.float(), second.float()))


class FCNNSUB(nn.Module):
    def __init__(self, fingerprint_dim: int, hidden_dims: tuple[int, ...], dropout: float):
        super().__init__()
        self.classifier = MatchedClassifier(4 * int(fingerprint_dim), hidden_dims, dropout)

    def forward(
        self, core: torch.Tensor, first_substituent: torch.Tensor, second_substituent: torch.Tensor
    ) -> torch.Tensor:
        return self.classifier(
            fuse_sub(core.float(), first_substituent.float(), second_substituent.float())
        )


@dataclass(frozen=True)
class MPNNConfig:
    dim: int = 80
    conv_num: int = 3
    hidden_dims: tuple[int, ...] = (256, 64)
    dropout: float = 0.2
    cuda: bool = False
    agg_depth: int = 1


class _SharedMPNNBase(nn.Module):
    def __init__(self, config: MPNNConfig, fusion_blocks: int):
        super().__init__()
        from BaseFunctions_NN import MPNEncoder

        self.encoder = MPNEncoder(
            {
                "dim": int(config.dim),
                "ConvNum": int(config.conv_num),
                "agg_depth": int(config.agg_depth),
                "cuda": bool(config.cuda),
            }
        )
        self.classifier = MatchedClassifier(
            int(config.dim) * int(fusion_blocks), config.hidden_dims, config.dropout
        )


class MPNNMMP(_SharedMPNNBase):
    def __init__(self, config: MPNNConfig):
        super().__init__(config, fusion_blocks=3)

    def forward(self, first_graph, second_graph) -> torch.Tensor:
        first = self.encoder(first_graph)
        second = self.encoder(second_graph)
        return self.classifier(fuse_mmp(first, second))


class MPNNSUB(_SharedMPNNBase):
    def __init__(self, config: MPNNConfig):
        super().__init__(config, fusion_blocks=4)

    def forward(self, core_graph, first_substituent_graph, second_substituent_graph) -> torch.Tensor:
        core = self.encoder(core_graph)
        first = self.encoder(first_substituent_graph)
        second = self.encoder(second_substituent_graph)
        return self.classifier(fuse_sub(core, first, second))


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
