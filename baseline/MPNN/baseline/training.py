from __future__ import annotations

from dataclasses import asdict, dataclass
import random
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from baseline.data import FixedFold, load_fixed_fold
from baseline.metrics import evaluate_binary_classification, select_validation_threshold
from baseline.models import MPNNSepConfig, OfficialSeparatedMPNN
from baseline.results import PREDICTION_COLUMNS, save_parameters, save_run_outputs


@dataclass(frozen=True)
class TrainingSettings:
    device: str = "cpu"
    batch_size: int = 128
    num_workers: int = 0
    n_trials: int = 100
    search_epochs: int = 50
    epochs: int = 100


@dataclass
class PredictionBundle:
    row_ids: np.ndarray
    labels: np.ndarray
    probabilities: np.ndarray
    loss: float


class SeparatedGraphDataset(Dataset):
    def __init__(self, data: pd.DataFrame):
        self.core = data["core"].astype(str).tolist()
        self.sub1 = data["substituent1"].astype(str).tolist()
        self.sub2 = data["substituent2"].astype(str).tolist()
        self.labels = data["label"].astype(float).tolist()
        self.row_ids = data["row_id"].astype(int).tolist()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        return (
            self.core[index],
            self.sub1[index],
            self.sub2[index],
            self.labels[index],
            self.row_ids[index],
        )


def _normalize_attachment(smiles: str) -> str:
    import re

    return re.sub(r"R\d", "*", smiles).replace("[*]", "*")


def collate_separated_graphs(batch):
    from BaseFunctions_NN import BatchMolGraph, MolGraph

    core_graphs = []
    sub1_graphs = []
    sub2_graphs = []
    labels = []
    row_ids = []
    for core, sub1, sub2, label, row_id in batch:
        core_graphs.append(MolGraph(_normalize_attachment(core)))
        sub1_graphs.append(MolGraph(_normalize_attachment(sub1)))
        sub2_graphs.append(MolGraph(_normalize_attachment(sub2)))
        labels.append(label)
        row_ids.append(row_id)
    return (
        BatchMolGraph(core_graphs),
        BatchMolGraph(sub1_graphs),
        BatchMolGraph(sub2_graphs),
        torch.tensor(labels, dtype=torch.float32).reshape(-1, 1),
        torch.tensor(row_ids, dtype=torch.int64),
    )


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> torch.device:
    device = torch.device(requested)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA device requested but CUDA is unavailable: {requested}")
        index = 0 if device.index is None else int(device.index)
        if index >= torch.cuda.device_count():
            raise RuntimeError(
                f"CUDA device {index} requested but only {torch.cuda.device_count()} devices are visible"
            )
        torch.cuda.set_device(index)
    return device


def positive_class_weight(labels) -> int:
    values = np.asarray(labels, dtype=int).reshape(-1)
    positives = int(np.sum(values == 1))
    negatives = int(np.sum(values == 0))
    if positives == 0 or negatives == 0:
        raise ValueError("weighted BCE requires both positive and negative training samples")
    return int(negatives / positives)


def checkpoint_rank(metrics: dict[str, float], validation_bce: float) -> tuple[float, ...]:
    return (
        float(metrics["BA"]),
        float(metrics["MCC"]),
        float(metrics["AUC"]),
        -float(validation_bce),
    )


def _loader(data: pd.DataFrame, settings: TrainingSettings, shuffle: bool, seed: int) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return DataLoader(
        SeparatedGraphDataset(data),
        batch_size=min(int(settings.batch_size), len(data)),
        shuffle=shuffle,
        num_workers=int(settings.num_workers),
        collate_fn=collate_separated_graphs,
        generator=generator,
    )


def _loss_function(fixed_fold: FixedFold, device: torch.device) -> tuple[nn.Module, int]:
    weight = positive_class_weight(fixed_fold.train["label"].to_numpy())
    loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([weight], dtype=torch.float32, device=device))
    return loss, weight


def _train_epoch(model, loader, optimizer, loss_function, device: torch.device) -> float:
    model.train()
    total_loss = 0.0
    total_samples = 0
    for core, sub1, sub2, labels, _ in loader:
        labels = labels.to(device)
        logits = model(core, sub1, sub2)
        loss = loss_function(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        batch_size = int(labels.shape[0])
        total_loss += float(loss.detach().cpu()) * batch_size
        total_samples += batch_size
    return total_loss / total_samples


def _predict(model, loader, loss_function, device: torch.device) -> PredictionBundle:
    model.eval()
    row_ids = []
    labels_all = []
    probabilities = []
    total_loss = 0.0
    total_samples = 0
    with torch.no_grad():
        for core, sub1, sub2, labels, batch_row_ids in loader:
            labels_device = labels.to(device)
            logits = model(core, sub1, sub2)
            loss = loss_function(logits, labels_device)
            probability = torch.sigmoid(logits)
            batch_size = int(labels.shape[0])
            total_loss += float(loss.detach().cpu()) * batch_size
            total_samples += batch_size
            row_ids.extend(batch_row_ids.numpy().reshape(-1).tolist())
            labels_all.extend(labels.numpy().reshape(-1).tolist())
            probabilities.extend(probability.detach().cpu().numpy().reshape(-1).tolist())
    return PredictionBundle(
        row_ids=np.asarray(row_ids, dtype=int),
        labels=np.asarray(labels_all, dtype=int),
        probabilities=np.asarray(probabilities, dtype=float),
        loss=total_loss / total_samples,
    )


def _model_config(parameters: dict, use_cuda: bool) -> MPNNSepConfig:
    return MPNNSepConfig(
        dim=int(parameters["dim"]),
        conv_num=int(parameters["conv_num"]),
        dropout=float(parameters["dropout"]),
        dnn_layers=int(parameters["dnn_layers"]),
        cuda=use_cuda,
    )


def _sample_parameters(trial: optuna.Trial) -> dict:
    return {
        "dim": trial.suggest_int("dim", 70, 100, step=10),
        "conv_num": trial.suggest_int("conv_num", 2, 4),
        "dropout": trial.suggest_float("dropout", 0.1, 0.3, step=0.05),
        "step_num": trial.suggest_int("step_num", 1, 3),
        "dnn_layers": trial.suggest_int("dnn_layers", 2, 8),
        "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
    }


def search_hyperparameters(
    fixed_fold: FixedFold,
    settings: TrainingSettings,
    device: torch.device,
) -> dict:
    if settings.n_trials < 1 or settings.search_epochs < 1:
        raise ValueError("n_trials and search_epochs must both be positive")
    loss_function, _ = _loss_function(fixed_fold, device)

    def objective(trial: optuna.Trial) -> float:
        parameters = _sample_parameters(trial)
        set_global_seed(fixed_fold.seed + fixed_fold.fold * 1000 + trial.number)
        model = OfficialSeparatedMPNN(_model_config(parameters, device.type == "cuda")).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=float(parameters["lr"]))
        step_size = max(1, int(settings.search_epochs / int(parameters["step_num"])))
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=0.1)
        train_loader = _loader(
            fixed_fold.train, settings, True, fixed_fold.seed + fixed_fold.fold * 1000 + trial.number
        )
        validation_loader = _loader(fixed_fold.validation, settings, False, fixed_fold.seed)
        best_rank = None
        for epoch in range(settings.search_epochs):
            _train_epoch(model, train_loader, optimizer, loss_function, device)
            validation = _predict(model, validation_loader, loss_function, device)
            metrics = select_validation_threshold(validation.labels, validation.probabilities)
            rank = checkpoint_rank(metrics, validation.loss)
            if best_rank is None or rank > best_rank:
                best_rank = rank
            scheduler.step()
            trial.report(float(metrics["BA"]), epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()
        trial.set_user_attr("best_rank", list(best_rank))
        return float(best_rank[0])

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=fixed_fold.seed + fixed_fold.fold),
        pruner=optuna.pruners.MedianPruner(),
    )
    study.optimize(objective, n_trials=int(settings.n_trials))
    completed = [
        trial
        for trial in study.trials
        if trial.state == optuna.trial.TrialState.COMPLETE and "best_rank" in trial.user_attrs
    ]
    if not completed:
        raise RuntimeError("hyperparameter search produced no completed trial")
    best_trial = max(completed, key=lambda trial: tuple(trial.user_attrs["best_rank"]))
    return dict(best_trial.params)


def _cpu_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def train_selected_model(
    fixed_fold: FixedFold,
    parameters: dict,
    settings: TrainingSettings,
    device: torch.device,
):
    set_global_seed(fixed_fold.seed + fixed_fold.fold * 1000)
    model = OfficialSeparatedMPNN(_model_config(parameters, device.type == "cuda")).to(device)
    loss_function, class_weight = _loss_function(fixed_fold, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(parameters["lr"]))
    step_size = max(1, int(settings.epochs / int(parameters["step_num"])))
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=0.1)
    train_loader = _loader(
        fixed_fold.train, settings, True, fixed_fold.seed + fixed_fold.fold * 1000
    )
    validation_loader = _loader(fixed_fold.validation, settings, False, fixed_fold.seed)
    best = None
    last_train_loss = None
    for epoch in range(settings.epochs):
        last_train_loss = _train_epoch(model, train_loader, optimizer, loss_function, device)
        validation = _predict(model, validation_loader, loss_function, device)
        validation_metrics = select_validation_threshold(
            validation.labels, validation.probabilities
        )
        rank = checkpoint_rank(validation_metrics, validation.loss)
        if best is None or rank > best["rank"]:
            best = {
                "rank": rank,
                "epoch": epoch + 1,
                "state_dict": _cpu_state_dict(model),
                "threshold": float(validation_metrics["threshold"]),
                "validation_metrics": validation_metrics,
                "validation_bce": float(validation.loss),
                "train_loss": float(last_train_loss),
            }
        scheduler.step()
    if best is None:
        raise RuntimeError("no validation checkpoint was produced")
    model.load_state_dict(best["state_dict"])
    return model, loss_function, class_weight, best


def run_mpnn_sep(
    target: str,
    seed: int,
    fold_number: int,
    data_dir: str | Path,
    split_dir: str | Path,
    result_dir: str | Path,
    settings: TrainingSettings,
) -> Path:
    device = resolve_device(settings.device)
    fixed_fold = load_fixed_fold(target, seed, fold_number, data_dir, split_dir)
    parameters = search_hyperparameters(fixed_fold, settings, device)
    model, loss_function, class_weight, best = train_selected_model(
        fixed_fold, parameters, settings, device
    )
    test_loader = _loader(fixed_fold.test, settings, False, seed)
    test = _predict(model, test_loader, loss_function, device)
    test_predictions = (test.probabilities >= best["threshold"]).astype(int)
    metrics = evaluate_binary_classification(
        test.labels, test_predictions, test.probabilities
    )
    predictions = pd.DataFrame(
        {
            "row_id": test.row_ids,
            "y_true": test.labels,
            "y_pred": test_predictions,
            "y_score": test.probabilities,
        },
        columns=PREDICTION_COLUMNS,
    )
    output = save_run_outputs(
        result_dir,
        target,
        "MPNN_sep",
        seed,
        fold_number,
        metrics,
        predictions,
        metadata={
            "best_epoch": best["epoch"],
            "train_loss": best["train_loss"],
            "val_metric": best["validation_metrics"]["BA"],
            "val_MCC": best["validation_metrics"]["MCC"],
            "val_AUC": best["validation_metrics"]["AUC"],
            "val_BCE": best["validation_bce"],
            "threshold": best["threshold"],
            "test_size": len(test.labels),
            "positive_count": int(np.sum(test.labels == 1)),
            "negative_count": int(np.sum(test.labels == 0)),
            "class_weight": class_weight,
        },
    )
    torch.save(
        {
            "model_state_dict": best["state_dict"],
            "model_config": asdict(_model_config(parameters, device.type == "cuda")),
            "parameters": parameters,
            "best_epoch": best["epoch"],
            "validation_threshold": best["threshold"],
        },
        output / "best_checkpoint.pt",
    )
    save_parameters(
        output / "params.json",
        {
            **parameters,
            "batch_size": settings.batch_size,
            "search_epochs": settings.search_epochs,
            "epochs": settings.epochs,
            "gamma": 0.1,
            "agg_depth": 1,
        },
    )
    return output

