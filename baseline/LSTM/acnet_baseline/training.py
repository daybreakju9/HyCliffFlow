from __future__ import annotations

import copy
import random
from dataclasses import asdict, dataclass, replace
from typing import Any, Callable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from ACNet.TrainingFramework.Scheduler import PolynomialDecayLR

from .config import ModelHyperparameters, official_medium_hparams
from .data import ECFPPairDataset, FoldBundle, input_columns, validate_setting
from .metrics import compute_metrics, select_threshold
from .models import ECFPMLP


@dataclass(frozen=True)
class TrainingConfig:
    device: str
    seed: int
    setting: str = "mmp"
    max_epochs: int = 300
    batch_size: int = 256
    patience: int = 12
    num_workers: int = 0
    radius: int = 2
    n_bits: int = 1024
    hidden_layers: tuple[int, ...] = (512, 128, 32)
    dropout: float = 0.4
    model_name: str = "ecfp_mlp"


@dataclass(frozen=True)
class FoldTrainingResult:
    target: str
    model: str
    setting: str
    seed: int
    fold: int
    best_epoch: int
    threshold: float
    metrics: dict[str, float]
    test_labels: list[int]
    test_probabilities: list[float]
    test_predictions: list[int]
    test_sample_ids: list[int]
    validation_evaluations: int
    test_evaluations: int
    max_sequence_length: int
    max_sequence_length_source: str
    config: dict[str, Any]


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except TypeError:
        torch.use_deterministic_algorithms(True)


def class_weights(labels) -> torch.Tensor:
    labels_array = np.asarray(labels, dtype=np.int64).reshape(-1)
    counts = np.bincount(labels_array, minlength=2)
    if (counts == 0).any():
        raise ValueError("class weights require both classes in the training split")
    return torch.tensor(len(labels_array) / counts, dtype=torch.float32)


def _loader(
    frame,
    setting: str,
    hparams: ModelHyperparameters,
    batch_size: int,
    shuffle: bool,
    seed: int,
    num_workers: int,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)

    def seed_worker(worker_id: int) -> None:
        worker_seed = seed + worker_id
        random.seed(worker_seed)
        np.random.seed(worker_seed)

    return DataLoader(
        ECFPPairDataset(
            frame,
            setting,
            radius=hparams.radius,
            n_bits=hparams.n_bits,
        ),
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
        num_workers=num_workers,
        worker_init_fn=seed_worker if num_workers else None,
        generator=generator,
        pin_memory=False,
    )


def _predict(model: nn.Module, loader: DataLoader, device: torch.device):
    labels: list[int] = []
    probabilities: list[float] = []
    sample_ids: list[int] = []
    model.eval()
    with torch.no_grad():
        for features, batch_labels, batch_sample_ids in loader:
            output = model(features.to(device))
            if output.ndim != 2 or output.shape[1] != 2:
                raise RuntimeError(f"expected [batch, 2] output, got {output.shape}")
            labels.extend(batch_labels.cpu().tolist())
            probabilities.extend(output[:, 1].detach().cpu().tolist())
            sample_ids.extend(batch_sample_ids.cpu().tolist())
    return labels, probabilities, sample_ids


def _train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    loss_sum = 0.0
    sample_count = 0
    for features, labels, _ in loader:
        features = features.to(device)
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(features)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        batch_size = int(labels.shape[0])
        loss_sum += float(loss.detach().cpu()) * batch_size
        sample_count += batch_size
    return loss_sum / sample_count


def _effective_hparams(config: TrainingConfig) -> ModelHyperparameters:
    return replace(
        official_medium_hparams(),
        radius=int(config.radius),
        n_bits=int(config.n_bits),
        dnn_layers=tuple(config.hidden_layers),
        drop_rate=float(config.dropout),
        max_epochs=int(config.max_epochs),
        batch_size=int(config.batch_size),
    )


def train_fold(
    config: TrainingConfig,
    bundle: FoldBundle,
    *,
    checkpoint_callback: Callable[[nn.Module], None] | None = None,
) -> FoldTrainingResult:
    if config.model_name.lower() in {"gru", "lstm"}:
        from .recurrent_training import TrainingConfig as RecurrentTrainingConfig, train_fold as train_recurrent
        recurrent_config = RecurrentTrainingConfig(**{
            name: getattr(config, name)
            for name in RecurrentTrainingConfig.__dataclass_fields__
        })
        return train_recurrent(
            recurrent_config, bundle, checkpoint_callback=checkpoint_callback
        )
    if config.model_name.lower() != "ecfp_mlp":
        raise ValueError("model must be ecfp_mlp, gru or lstm")
    device = torch.device(config.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA was requested but is unavailable: {device}")
    set_deterministic_seed(config.seed)
    setting = validate_setting(config.setting)
    hparams = _effective_hparams(config)
    seed_base = int(config.seed) + int(bundle.fold) * 1000
    train_loader = _loader(
        bundle.train, setting, hparams, hparams.batch_size, True,
        seed_base + 1, config.num_workers,
    )
    validation_loader = _loader(
        bundle.validation, setting, hparams, hparams.batch_size, False,
        seed_base + 2, config.num_workers,
    )

    model = ECFPMLP(
        n_bits=hparams.n_bits,
        hidden_layers=hparams.dnn_layers,
        dropout=hparams.drop_rate,
    ).to(device)
    weights = class_weights(bundle.train["label"]).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=hparams.learning_rate,
        weight_decay=hparams.weight_decay,
    )
    scheduler = PolynomialDecayLR(
        optimizer,
        hparams.warmup_epochs,
        hparams.lr_max_epochs,
        hparams.learning_rate,
        hparams.end_lr,
        hparams.polynomial_power,
    )

    best_state = None
    best_score = float("-inf")
    best_threshold = 0.5
    best_epoch = 0
    epochs_without_improvement = 0
    validation_evaluations = 0
    for epoch in range(1, hparams.max_epochs + 1):
        _train_epoch(model, train_loader, optimizer, criterion, device)
        validation_labels, validation_probabilities, _ = _predict(
            model, validation_loader, device
        )
        validation_evaluations += 1
        selection = select_threshold(
            validation_labels, validation_probabilities, objective="BA"
        )
        if selection.score > best_score:
            best_score = selection.score
            best_threshold = selection.threshold
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        scheduler.step()
        if epochs_without_improvement >= config.patience:
            break
    if best_state is None:
        raise RuntimeError("training completed without a validation checkpoint")

    model.load_state_dict(best_state)
    if checkpoint_callback is not None:
        checkpoint_callback(model)
    test_loader = _loader(
        bundle.test, setting, hparams, hparams.batch_size, False,
        seed_base + 3, config.num_workers,
    )
    test_labels, test_probabilities, test_sample_ids = _predict(
        model, test_loader, device
    )
    metrics = compute_metrics(test_labels, test_probabilities, best_threshold)
    test_predictions = [
        int(probability >= best_threshold) for probability in test_probabilities
    ]
    columns = input_columns(setting)
    return FoldTrainingResult(
        target=bundle.target,
        model="ecfp_mlp",
        setting=setting,
        seed=bundle.seed,
        fold=bundle.fold,
        best_epoch=best_epoch,
        threshold=float(best_threshold),
        metrics=metrics,
        test_labels=test_labels,
        test_probabilities=test_probabilities,
        test_predictions=test_predictions,
        test_sample_ids=test_sample_ids,
        validation_evaluations=validation_evaluations,
        test_evaluations=1,
        max_sequence_length=0,
        max_sequence_length_source="not_applicable_ecfp",
        config={
            **asdict(config),
            "implementation_origin": (
                "official_acnet_fpmlp_pair_adapter"
                if setting == "mmp"
                else "experimental_ecfp_core_sub_extension"
            ),
            "input_columns": list(columns),
            "fingerprint": {
                "type": "Morgan",
                "radius": hparams.radius,
                "n_bits": hparams.n_bits,
            },
            "parameter_count": sum(p.numel() for p in model.parameters()),
            "fusion": (
                "concat(fp(mol1),fp(mol2))"
                if setting == "mmp"
                else "concat(fp(core)+fp(sub1),fp(core)+fp(sub2))"
            ),
            "official_medium_defaults": asdict(official_medium_hparams()),
            "effective_hyperparameters": asdict(hparams),
            "class_weights": weights.detach().cpu().tolist(),
            "loader_seeds": {
                "train": seed_base + 1,
                "validation": seed_base + 2,
                "test": seed_base + 3,
            },
            "worker_seeding": "loader_seed_plus_worker_id",
        },
    )
