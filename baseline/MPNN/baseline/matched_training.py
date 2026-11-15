from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import random
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, Dataset

from baseline.config import FamilyConfig, load_family_config
from baseline.data import FixedFold, load_fixed_fold
from baseline.fingerprints import MorganConfig, morgan_fingerprint, normalize_attachment_smiles
from baseline.matched_models import FCNNMMP, FCNNSUB, MPNNConfig, MPNNMMP, MPNNSUB, count_trainable_parameters
from baseline.metrics import evaluate_binary_classification, select_validation_threshold


MATCHED_MODELS = ("fcnn_mmp", "fcnn_sub", "mpnn_mmp", "mpnn_sub")
DISPLAY_NAMES = {
    "fcnn_mmp": "FCNN-MMP",
    "fcnn_sub": "FCNN-SUB",
    "mpnn_mmp": "MPNN-MMP",
    "mpnn_sub": "MPNN-SUB",
}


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


def checkpoint_rank(metrics: dict[str, float], validation_bce: float) -> tuple[float, ...]:
    return (
        float(metrics["BA"]),
        float(metrics["MCC"]),
        float(metrics["AUC"]),
        -float(validation_bce),
    )


def capture_rng_state(generator: torch.Generator) -> dict[str, Any]:
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": {
            "bit_generator": numpy_state[0],
            "keys": numpy_state[1].tolist(),
            "position": numpy_state[2],
            "has_gauss": numpy_state[3],
            "cached_gaussian": numpy_state[4],
        },
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "loader_generator": generator.get_state(),
    }


def restore_rng_state(state: dict[str, Any], generator: torch.Generator) -> None:
    random.setstate(state["python"])
    numpy_state = state["numpy"]
    np.random.set_state(
        (
            numpy_state["bit_generator"],
            np.asarray(numpy_state["keys"], dtype=np.uint32),
            int(numpy_state["position"]),
            int(numpy_state["has_gauss"]),
            float(numpy_state["cached_gaussian"]),
        )
    )
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and state.get("torch_cuda"):
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    generator.set_state(state["loader_generator"])


@dataclass(frozen=True)
class MatchedPrediction:
    row_ids: np.ndarray
    labels: np.ndarray
    probabilities: np.ndarray
    loss: float


class PairDataset(Dataset):
    def __init__(self, data: pd.DataFrame, model_name: str):
        self.data = data.reset_index(drop=True)
        self.model_name = model_name

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int):
        row = self.data.iloc[index]
        if self.model_name.endswith("_mmp"):
            fields = (str(row["smiles1"]), str(row["smiles2"]))
        else:
            fields = (str(row["core"]), str(row["substituent1"]), str(row["substituent2"]))
        return (*fields, float(row["label"]), int(row["row_id"]))


def matched_run_directory(
    result_dir: str | Path, model: str, target: str, seed: int, fold: int
) -> Path:
    display = DISPLAY_NAMES.get(model, model)
    return Path(result_dir) / display / target / f"seed_{int(seed)}" / f"fold_{int(fold)}"


def completed_run(output: str | Path, force: bool) -> bool:
    if force:
        return False
    path = Path(output) / "metrics.json"
    if not path.is_file():
        return False
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("status") == "completed"
    except (json.JSONDecodeError, OSError):
        return False


def prepare_run_directory(output: str | Path, force: bool) -> Path:
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    if force:
        marker = destination / "metrics.json"
        if marker.exists():
            marker.unlink()
    return destination


def _atomic_text(path: Path, content: str) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def _atomic_torch_save(payload: Any, path: Path) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def save_completed_metrics(output: str | Path, metrics: dict, metadata: dict) -> None:
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    payload = {"status": "completed", **metrics, **metadata}
    _atomic_text(destination / "metrics.json", json.dumps(payload, indent=2, sort_keys=True))


def make_prediction_frame(
    bundle: MatchedPrediction, threshold: float, split: str
) -> pd.DataFrame:
    predictions = (bundle.probabilities >= float(threshold)).astype(int)
    return pd.DataFrame(
        {
            "row_id": bundle.row_ids,
            "y_true": bundle.labels,
            "y_pred": predictions,
            "y_score": bundle.probabilities,
            "probability": bundle.probabilities,
            "threshold": float(threshold),
            "split": split,
        }
    )


def _family_path(model_name: str, config_dir: str | Path) -> Path:
    return Path(config_dir) / ("fcnn.yaml" if model_name.startswith("fcnn") else "mpnn.yaml")


def _build_model(model_name: str, config: FamilyConfig, use_cuda: bool) -> nn.Module:
    hidden = tuple(int(value) for value in config.model["hidden_dims"])
    dropout = float(config.model["dropout"])
    if model_name == "fcnn_mmp":
        return FCNNMMP(int(config.representation["n_bits"]), hidden, dropout)
    if model_name == "fcnn_sub":
        return FCNNSUB(int(config.representation["n_bits"]), hidden, dropout)
    mpnn = MPNNConfig(
        dim=int(config.model["dim"]),
        conv_num=int(config.model["conv_num"]),
        hidden_dims=hidden,
        dropout=dropout,
        cuda=use_cuda,
        agg_depth=int(config.model["agg_depth"]),
    )
    if model_name == "mpnn_mmp":
        return MPNNMMP(mpnn)
    if model_name == "mpnn_sub":
        return MPNNSUB(mpnn)
    raise ValueError(f"unsupported matched model: {model_name}")


def _collate_factory(model_name: str, config: FamilyConfig):
    fingerprint_cache: dict[str, np.ndarray] = {}
    graph_cache: dict[str, Any] = {}

    def collate(batch):
        field_count = 2 if model_name.endswith("_mmp") else 3
        columns = list(zip(*batch))
        encoded = []
        if model_name.startswith("fcnn"):
            fp_config = MorganConfig(
                radius=int(config.representation["radius"]),
                n_bits=int(config.representation["n_bits"]),
                use_chirality=bool(config.representation["use_chirality"]),
            )
            for values in columns[:field_count]:
                arrays = []
                for smiles in values:
                    if smiles not in fingerprint_cache:
                        fingerprint_cache[smiles] = morgan_fingerprint(smiles, fp_config)
                    arrays.append(fingerprint_cache[smiles])
                encoded.append(torch.from_numpy(np.stack(arrays)).float())
        else:
            from BaseFunctions_NN import BatchMolGraph, MolGraph

            for values in columns[:field_count]:
                graphs = []
                for smiles in values:
                    normalized = normalize_attachment_smiles(smiles)
                    if normalized not in graph_cache:
                        graph_cache[normalized] = MolGraph(normalized)
                    graphs.append(graph_cache[normalized])
                encoded.append(BatchMolGraph(graphs))
        labels = torch.tensor(columns[field_count], dtype=torch.float32).reshape(-1, 1)
        row_ids = torch.tensor(columns[field_count + 1], dtype=torch.int64)
        return (*encoded, labels, row_ids)

    return collate


def _loader(
    data: pd.DataFrame, model_name: str, config: FamilyConfig, shuffle: bool, seed: int, workers: int
) -> DataLoader:
    generator = torch.Generator().manual_seed(int(seed))
    return DataLoader(
        PairDataset(data, model_name),
        batch_size=min(config.training.batch_size, len(data)),
        shuffle=shuffle,
        num_workers=int(workers),
        collate_fn=_collate_factory(model_name, config),
        generator=generator,
    )


def _forward(model: nn.Module, batch, device: torch.device, swapped: bool = False):
    inputs = list(batch[:-2])
    if swapped:
        if len(inputs) == 2:
            inputs[0], inputs[1] = inputs[1], inputs[0]
        else:
            inputs[1], inputs[2] = inputs[2], inputs[1]
    inputs = [value.to(device) if isinstance(value, torch.Tensor) else value for value in inputs]
    return model(*inputs)


def _predict(model, loader, loss_function, device, swapped: bool = False) -> MatchedPrediction:
    model.eval()
    ids, labels, probabilities = [], [], []
    total_loss = 0.0
    total = 0
    with torch.no_grad():
        for batch in loader:
            batch_labels = batch[-2].to(device)
            logits = _forward(model, batch, device, swapped=swapped)
            loss = loss_function(logits, batch_labels)
            size = int(batch_labels.shape[0])
            total_loss += float(loss.detach().cpu()) * size
            total += size
            ids.extend(batch[-1].numpy().tolist())
            labels.extend(batch[-2].numpy().reshape(-1).tolist())
            probabilities.extend(torch.sigmoid(logits).detach().cpu().numpy().reshape(-1).tolist())
    return MatchedPrediction(
        np.asarray(ids, dtype=int),
        np.asarray(labels, dtype=int),
        np.asarray(probabilities, dtype=float),
        total_loss / total,
    )


def _train_epoch(model, loader, optimizer, loss_function, device) -> float:
    model.train()
    total_loss, total = 0.0, 0
    for batch in loader:
        labels = batch[-2].to(device)
        logits = _forward(model, batch, device)
        loss = loss_function(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        size = int(labels.shape[0])
        total_loss += float(loss.detach().cpu()) * size
        total += size
    return total_loss / total


def _class_balance(fold: FixedFold) -> tuple[int, int, float]:
    positives = int((fold.train["label"] == 1).sum())
    negatives = int((fold.train["label"] == 0).sum())
    if positives == 0 or negatives == 0:
        raise ValueError("training split must contain both classes")
    return positives, negatives, negatives / positives


def _cpu_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def run_matched_baseline(
    model_name: str,
    target: str,
    seed: int,
    fold_number: int,
    data_dir: str | Path,
    split_dir: str | Path,
    result_dir: str | Path,
    config_dir: str | Path = "configs",
    device_name: str = "cpu",
    force: bool = False,
    num_workers: int = 0,
    epochs_override: int | None = None,
) -> Path:
    if model_name not in MATCHED_MODELS:
        raise ValueError(f"unsupported matched model: {model_name}")
    output = matched_run_directory(result_dir, model_name, target, seed, fold_number)
    if completed_run(output, force):
        print(f"skip completed: {output}", flush=True)
        return output
    prepare_run_directory(output, force)
    config = load_family_config(_family_path(model_name, config_dir))
    if epochs_override is not None:
        config = replace(config, training=replace(config.training, epochs=int(epochs_override)))
    effective_config = {
        "family": config.family,
        "representation": config.representation,
        "model": config.model,
        "training": asdict(config.training),
    }
    config_digest = hashlib.sha256(
        json.dumps(effective_config, sort_keys=True).encode("utf-8")
    ).hexdigest()
    run_identity = {
        "model": model_name,
        "target": target,
        "seed": int(seed),
        "fold": int(fold_number),
    }
    _atomic_text(output / "config.yaml", yaml.safe_dump(effective_config, sort_keys=False))
    device = resolve_device(device_name)
    fold = load_fixed_fold(target, seed, fold_number, data_dir, split_dir)
    set_global_seed(seed + fold_number * 1000)
    model = _build_model(model_name, config, device.type == "cuda").to(device)
    train_positive, train_negative, pos_weight = _class_balance(fold)
    loss_function = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=config.training.step_size, gamma=config.training.gamma
    )
    train_loader = _loader(fold.train, model_name, config, True, seed + fold_number * 1000, num_workers)
    validation_loader = _loader(fold.validation, model_name, config, False, seed, num_workers)
    test_loader = _loader(fold.test, model_name, config, False, seed, num_workers)

    start_epoch, best, history = 0, None, []
    last_path = output / "last_checkpoint.pt"
    if last_path.is_file() and not force:
        checkpoint = torch.load(last_path, map_location=device)
        if checkpoint.get("run_identity") != run_identity:
            raise RuntimeError("last_checkpoint.pt belongs to a different run")
        if checkpoint.get("config_digest") != config_digest:
            raise RuntimeError("config changed since last checkpoint; use --force to restart")
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = int(checkpoint["epoch"])
        best = checkpoint.get("best")
        history = list(checkpoint.get("history", []))
        if "rng_state" not in checkpoint:
            raise RuntimeError("checkpoint lacks deterministic resume state; use --force to restart")
        restore_rng_state(checkpoint["rng_state"], train_loader.generator)

    stale_epochs = 0 if best is None else int(best.get("stale_epochs", 0))
    epoch_numbers = range(start_epoch, config.training.epochs)
    if stale_epochs >= config.training.patience:
        epoch_numbers = range(0)
    for epoch in epoch_numbers:
        train_loss = _train_epoch(model, train_loader, optimizer, loss_function, device)
        validation = _predict(model, validation_loader, loss_function, device)
        validation_metrics = select_validation_threshold(validation.labels, validation.probabilities)
        rank = checkpoint_rank(validation_metrics, validation.loss)
        row = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_BCE": validation.loss,
            **{f"val_{key}": validation_metrics[key] for key in ("BA", "TPR", "TNR", "MCC", "F1", "AUC")},
            "selected_threshold": validation_metrics["threshold"],
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        if best is None or rank > tuple(best["rank"]):
            best = {
                "rank": list(rank),
                "epoch": epoch + 1,
                "threshold": float(validation_metrics["threshold"]),
                "validation_metrics": validation_metrics,
                "validation_bce": float(validation.loss),
                "state_dict": _cpu_state(model),
                "stale_epochs": 0,
            }
            stale_epochs = 0
            _atomic_torch_save(best, output / "best_checkpoint.pt")
        else:
            stale_epochs += 1
            best["stale_epochs"] = stale_epochs
        scheduler.step()
        _atomic_torch_save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best": best,
                "history": history,
                "run_identity": run_identity,
                "config_digest": config_digest,
                "rng_state": capture_rng_state(train_loader.generator),
            },
            last_path,
        )
        pd.DataFrame(history).to_csv(output / "training_log.csv", index=False)
        print(
            f"[{DISPLAY_NAMES[model_name]} {target} seed={seed} fold={fold_number}] "
            f"epoch={epoch + 1} train_loss={train_loss:.6f} val_BA={validation_metrics['BA']:.6f} "
            f"val_MCC={validation_metrics['MCC']:.6f} threshold={validation_metrics['threshold']:.6f}",
            flush=True,
        )
        if stale_epochs >= config.training.patience:
            break

    if best is None:
        raise RuntimeError("no validation checkpoint was produced")
    model.load_state_dict(best["state_dict"])
    test = _predict(model, test_loader, loss_function, device)
    swapped = _predict(model, test_loader, loss_function, device, swapped=True)
    test_frame = make_prediction_frame(test, best["threshold"], "test")
    test_frame.to_csv(output / "predictions.csv", index=False)
    symmetry = pd.DataFrame(
        {
            "row_id": test.row_ids,
            "original_prediction": test.probabilities,
            "swapped_prediction": swapped.probabilities,
            "absolute_difference": np.abs(test.probabilities - swapped.probabilities),
        }
    )
    symmetry.to_csv(output / "symmetry_audit.csv", index=False)
    metrics = evaluate_binary_classification(
        test.labels, test_frame["y_pred"].to_numpy(), test.probabilities
    )
    metadata = {
        "model": DISPLAY_NAMES[model_name],
        "target": target,
        "seed": int(seed),
        "fold": int(fold_number),
        "best_epoch": int(best["epoch"]),
        "best_val_BA": float(best["validation_metrics"]["BA"]),
        "best_val_MCC": float(best["validation_metrics"]["MCC"]),
        "best_val_AUC": float(best["validation_metrics"]["AUC"]),
        "best_val_BCE": float(best["validation_bce"]),
        "selected_threshold": float(best["threshold"]),
        "train_positive": train_positive,
        "train_negative": train_negative,
        "pos_weight": float(pos_weight),
        "trainable_parameters": count_trainable_parameters(model),
        "symmetry_max_abs_difference": float(symmetry["absolute_difference"].max()),
    }
    run_metadata = {
        **metadata,
        "representation_status": "representation-matched; not an official representation reproduction",
        "encoder_sharing": "shared" if model_name.startswith("mpnn") else None,
        "device": str(device),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_text(output / "run_metadata.json", json.dumps(run_metadata, indent=2, sort_keys=True))
    save_completed_metrics(output, metrics, metadata)
    return output
