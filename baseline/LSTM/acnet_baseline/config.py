from __future__ import annotations

from dataclasses import dataclass


TARGETS = (
    "thrombin",
    "mu_opioid_receptor",
    "melanocortin_receptor_4",
)

TARGET_ALIASES = {
    "thrombin": "thrombin",
    "mor": "mu_opioid_receptor",
    "mu_opioid_receptor": "mu_opioid_receptor",
    "mc4r": "melanocortin_receptor_4",
    "melanocortin_receptor_4": "melanocortin_receptor_4",
}

OFFICIAL_SEEDS = (42, 0, 2026)


@dataclass(frozen=True)
class ModelHyperparameters:
    radius: int
    n_bits: int
    dnn_layers: tuple[int, ...]
    drop_rate: float = 0.4
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    batch_size: int = 256
    max_epochs: int = 300
    warmup_epochs: int = 2
    lr_max_epochs: int = 300
    end_lr: float = 1e-9
    polynomial_power: float = 1.0


def normalize_target(target: str) -> str:
    normalized = target.strip().lower()
    try:
        return TARGET_ALIASES[normalized]
    except KeyError as exc:
        choices = ", ".join(TARGETS)
        raise ValueError(f"unknown target {target!r}; choose one of: {choices}") from exc



@dataclass(frozen=True)
class RecurrentModelHyperparameters:
    recurrent_layers: int
    fp_size: int
    dnn_layers: tuple[int, ...]
    drop_rate: float = 0.2
    learning_rate: float = 1e-3
    weight_decay: float = 10**-4.5
    batch_size: int = 256
    max_epochs: int = 300
    warmup_epochs: int = 2
    lr_max_epochs: int = 300
    end_lr: float = 1e-9
    polynomial_power: float = 1.0



def official_medium_hparams(model_name: str = "ecfp_mlp") -> ModelHyperparameters | RecurrentModelHyperparameters:
    normalized = model_name.lower()
    if normalized == "ecfp_mlp":
        return ModelHyperparameters(2, 1024, (512, 128, 32))
    if normalized == "gru":
        return RecurrentModelHyperparameters(2, 64, (128,))
    if normalized == "lstm":
        return RecurrentModelHyperparameters(2, 64, ())
    raise ValueError("model must be ecfp_mlp, gru or lstm")
