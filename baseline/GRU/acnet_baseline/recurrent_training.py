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

from .config import RecurrentModelHyperparameters as ModelHyperparameters, official_medium_hparams
from .data import FoldBundle, PairDataset, SmilesTokenizer, input_columns, validate_setting
from .metrics import compute_metrics, select_threshold
from .models import build_model


@dataclass(frozen=True)
class TrainingConfig:
    model_name: str
    device: str
    seed: int
    setting: str = "mmp"
    max_epochs: int = 300
    batch_size: int = 256
    patience: int = 12
    num_workers: int = 0


from .training import FoldTrainingResult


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
        # PyTorch releases before warn_only was added accept only enabled.
        torch.use_deterministic_algorithms(True)


def class_weights(labels) -> torch.Tensor:
    labels_array = np.asarray(labels, dtype=np.int64).reshape(-1)
    counts = np.bincount(labels_array, minlength=2)
    if (counts == 0).any():
        raise ValueError("class weights require both classes in the training split")
    return torch.tensor(len(labels_array) / counts, dtype=torch.float32)


def _sequence_lengths(
    bundle: FoldBundle, setting: str
) -> tuple[tuple[int, str], ...]:
    results = []
    for column in input_columns(setting):
        train_max = int(bundle.train[column].astype(str).str.len().max())
        target_max = max(
            train_max,
            int(bundle.validation[column].astype(str).str.len().max()),
            int(bundle.test[column].astype(str).str.len().max()),
        )
        source = "train" if target_max == train_max else "target_shape_only"
        results.append((target_max, source))
    return tuple(results)


def _loader(
    frame,
    setting: str,
    tokenizers: tuple[SmilesTokenizer, ...],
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
        PairDataset(frame, setting, tokenizers),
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
        for inputs, batch_labels, batch_sample_ids in loader:
            output = model(inputs)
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
    for inputs, labels, _ in loader:
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        batch_size = int(labels.shape[0])
        loss_sum += float(loss.detach().cpu()) * batch_size
        sample_count += batch_size
    return loss_sum / sample_count


def _effective_hparams(config: TrainingConfig) -> ModelHyperparameters:
    official = official_medium_hparams(config.model_name)
    return replace(
        official,
        max_epochs=int(config.max_epochs),
        batch_size=int(config.batch_size),
    )


def train_fold(
    config: TrainingConfig,
    bundle: FoldBundle,
    *,
    checkpoint_callback: Callable[[nn.Module], None] | None = None,
) -> FoldTrainingResult:
    device = torch.device(config.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA was requested but is unavailable: {device}")
    set_deterministic_seed(config.seed)
    setting = validate_setting(config.setting)
    hparams = _effective_hparams(config)
    columns = input_columns(setting)
    lengths = _sequence_lengths(bundle, setting)
    tokenizers = tuple(
        SmilesTokenizer(max_length, setting=setting)
        for max_length, _ in lengths
    )
    seed_base = int(config.seed) + int(bundle.fold) * 1000
    train_loader = _loader(
        bundle.train,
        setting,
        tokenizers,
        hparams.batch_size,
        True,
        seed_base + 1,
        config.num_workers,
    )
    validation_loader = _loader(
        bundle.validation,
        setting,
        tokenizers,
        hparams.batch_size,
        False,
        seed_base + 2,
        config.num_workers,
    )

    model = build_model(config.model_name, hparams, device, setting=setting)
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
            validation_labels,
            validation_probabilities,
            objective="BA",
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
        bundle.test,
        setting,
        tokenizers,
        hparams.batch_size,
        False,
        seed_base + 3,
        config.num_workers,
    )
    test_labels, test_probabilities, test_sample_ids = _predict(
        model, test_loader, device
    )
    test_evaluations = 1
    metrics = compute_metrics(test_labels, test_probabilities, best_threshold)
    test_predictions = [
        int(probability >= best_threshold) for probability in test_probabilities
    ]
    return FoldTrainingResult(
        target=bundle.target,
        model=config.model_name.lower(),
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
        test_evaluations=test_evaluations,
        max_sequence_length=max(length for length, _ in lengths),
        max_sequence_length_source=";".join(
            f"{column}:{source}"
            for column, (_, source) in zip(columns, lengths)
        ),
        config={
            **asdict(config),
            "implementation_origin": (
                "official_acnet_pair_adapter"
                if setting == "mmp"
                else "experimental_core_sub_extension"
            ),
            "input_columns": list(columns),
            "vocabulary": (
                "official_acnet"
                if setting == "mmp"
                else "official_acnet_plus_attachment_tokens"
            ),
            "parameter_count": sum(
                parameter.numel() for parameter in model.parameters()
            ),
            "fusion": (
                "concat(mol1,mol2)"
                if setting == "mmp"
                else "concat(core+sub1,core+sub2)"
            ),
            "official_medium_defaults": asdict(
                official_medium_hparams(config.model_name)
            ),
            "effective_hyperparameters": asdict(hparams),
            "class_weights": weights.detach().cpu().tolist(),
            "loader_seeds": {
                "train": seed_base + 1,
                "validation": seed_base + 2,
                "test": seed_base + 3,
            },
            "worker_seeding": "loader_seed_plus_worker_id",
            "sequence_lengths": {
                column: length
                for column, (length, _) in zip(columns, lengths)
            },
            "sequence_length_sources": {
                column: source
                for column, (_, source) in zip(columns, lengths)
            },
        },
    )
