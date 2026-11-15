from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn

from ACNet.Models.ClassifierModel import DNN

from .config import ModelHyperparameters, RecurrentModelHyperparameters
from .data import OFFICIAL_SMILES_DICTIONARY, SUB_SMILES_DICTIONARY, validate_setting


class ECFPMLP(nn.Module):
    """ACNet FPMLP Medium classifier over an ordered pair representation."""

    def __init__(
        self,
        n_bits: int = 1024,
        hidden_layers: tuple[int, ...] = (512, 128, 32),
        dropout: float = 0.4,
    ) -> None:
        super().__init__()
        self.n_bits = int(n_bits)
        opt = SimpleNamespace(args={"DropRate": float(dropout), "ClassNum": 2})
        self.classifier = DNN(
            input_size=2 * self.n_bits,
            layer_sizes=list(hidden_layers),
            output_size=2,
            opt=opt,
        )

    def forward(self, pair_features: torch.Tensor) -> torch.Tensor:
        if pair_features.ndim != 2 or pair_features.shape[1] != 2 * self.n_bits:
            raise ValueError(
                f"expected [batch, {2 * self.n_bits}] pair features, "
                f"got {tuple(pair_features.shape)}"
            )
        return self.classifier(pair_features)

def _official_options(hparams: RecurrentModelHyperparameters) -> SimpleNamespace:
    return SimpleNamespace(
        args={
            "ClassNum": 2,
            "DropRate": hparams.drop_rate,
        }
    )


class _ACPredRecurrent(nn.Module):
    """Exact recurrent pair representation used by official ACPredGRU/LSTM."""

    recurrent_type: type[nn.GRU] | type[nn.LSTM]

    def __init__(
        self,
        hparams: RecurrentModelHyperparameters,
        device: str | torch.device,
        setting: str = "mmp",
    ):
        super().__init__()
        self.device = torch.device(device)
        self.setting = validate_setting(setting)
        vocabulary_size = len(
            OFFICIAL_SMILES_DICTIONARY
            if self.setting == "mmp"
            else SUB_SMILES_DICTIONARY
        )
        self.embedding = nn.Embedding(
            vocabulary_size,
            hparams.fp_size,
            padding_idx=vocabulary_size - 1,
        )
        self.encoder = self.recurrent_type(
            input_size=hparams.fp_size,
            hidden_size=hparams.fp_size,
            num_layers=hparams.recurrent_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.classifier = DNN(
            input_size=2 * hparams.fp_size,
            output_size=2,
            layer_sizes=list(hparams.dnn_layers),
            opt=_official_options(hparams),
        )
        self.to(self.device)

    def _hidden(self, tokens: torch.Tensor) -> torch.Tensor:
        recurrent_output = self.encoder(self.embedding(tokens.to(self.device)))
        hidden = recurrent_output[1]
        if isinstance(hidden, tuple):
            hidden = hidden[0]
        return hidden.permute(1, 0, 2).sum(dim=1)

    def forward(self, inputs):
        if self.setting == "mmp":
            input1, input2 = inputs
            feature1 = self._hidden(input1)
            feature2 = self._hidden(input2)
        else:
            core_input, substituent1_input, substituent2_input = inputs
            core = self._hidden(core_input)
            feature1 = core + self._hidden(substituent1_input)
            feature2 = core + self._hidden(substituent2_input)
        pairwise_feature = torch.cat([feature1, feature2], dim=1)
        return self.classifier(pairwise_feature)


class ACPredGRU(_ACPredRecurrent):
    recurrent_type = nn.GRU


class ACPredLSTM(_ACPredRecurrent):
    recurrent_type = nn.LSTM


def build_model(
    model_name: str,
    hparams: ModelHyperparameters | RecurrentModelHyperparameters,
    device: str | torch.device,
    setting: str = "mmp",
) -> nn.Module:
    normalized = model_name.lower()
    if normalized == "ecfp_mlp":
        return ECFPMLP(hparams.n_bits, hparams.dnn_layers, hparams.drop_rate).to(device)
    if normalized == "gru":
        return ACPredGRU(hparams, device, setting)
    if normalized == "lstm":
        return ACPredLSTM(hparams, device, setting)
    raise ValueError("model must be ecfp_mlp, gru or lstm")
