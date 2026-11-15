from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    patience: int
    step_size: int
    gamma: float
    selection_metric: str


@dataclass(frozen=True)
class FamilyConfig:
    family: str
    representation: dict[str, Any]
    model: dict[str, Any]
    training: TrainingConfig
    source_path: Path


def load_family_config(path: str | Path) -> FamilyConfig:
    source = Path(path)
    payload = yaml.safe_load(source.read_text(encoding="utf-8"))
    training = TrainingConfig(**payload["training"])
    if training.epochs < 1 or training.batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")
    if training.selection_metric != "BA":
        raise ValueError("the unified checkpoint selection metric must be BA")
    return FamilyConfig(
        family=str(payload["family"]),
        representation=dict(payload["representation"]),
        model=dict(payload["model"]),
        training=training,
        source_path=source,
    )
