"""Single-fold optimization, checkpoint identity, and final prediction output."""

import csv
import json
import os
import random
import tempfile
import time
from pathlib import Path

import numpy as np

from painn_baseline.config import stable_hash
from painn_baseline.metrics import is_better_checkpoint, metrics_at_threshold, select_validation_threshold


class WeightedBCELoss:
    """Lazy proxy that keeps static commands independent of the torch runtime."""

    def __new__(cls, weights=None):
        import torch

        class _WeightedBCELoss(torch.nn.Module):
            def __init__(self, class_weights_value):
                super(_WeightedBCELoss, self).__init__()
                if class_weights_value is None:
                    self.class_weights = None
                else:
                    self.register_buffer(
                        "class_weights",
                        torch.as_tensor(class_weights_value, dtype=torch.float32),
                    )

            def forward(self, logits, targets):
                if self.class_weights is None:
                    return torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
                weights_tensor = self.class_weights.to(logits.device)
                sample_weights = torch.where(targets > 0.5, weights_tensor[1], weights_tensor[0])
                return torch.nn.functional.binary_cross_entropy_with_logits(
                    logits, targets, weight=sample_weights
                )

        return _WeightedBCELoss(weights)


def run_config_hash(config, run_identity):
    identity = {
        "dataset": str(run_identity["dataset"]),
        "seed": int(run_identity["seed"]),
        "fold": int(run_identity["fold"]),
        "smoke_test": bool(run_identity.get("smoke_test", False)),
    }
    return stable_hash({"config": config, "run_identity": identity})


def validate_checkpoint_identity(payload, dataset, seed, fold, config_hash):
    expected = {"dataset": str(dataset), "seed": int(seed), "fold": int(fold)}
    actual = payload.get("run_identity") or {}
    for key, expected_value in expected.items():
        if actual.get(key) != expected_value:
            raise ValueError(
                "checkpoint {} mismatch: expected {!r}, found {!r}".format(
                    key, expected_value, actual.get(key)
                )
            )
    if payload.get("config_hash") != config_hash:
        raise ValueError(
            "checkpoint config hash mismatch: expected {}, found {}".format(
                config_hash, payload.get("config_hash")
            )
        )
    return True


def set_reproducible_seed(seed):
    import torch

    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", suffix=".tmp", prefix=path.name,
        dir=str(path.parent), delete=False,
    )
    try:
        with handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        os.replace(handle.name, str(path))
    finally:
        if os.path.exists(handle.name):
            os.remove(handle.name)


def _atomic_torch_save(path, payload):
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(suffix=".tmp", prefix=path.name, dir=str(path.parent))
    os.close(descriptor)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, str(path))
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def _move_batch(batch, device):
    from painn_baseline.model import model_inputs

    return model_inputs(batch, device), batch["labels"].to(device)


def _predict_loader(model, loader, device, criterion):
    import torch

    labels = []
    probabilities = []
    sample_ids = []
    pair_ids = []
    total_loss = 0.0
    total_samples = 0
    model.eval()
    with torch.no_grad():
        for batch in loader:
            inputs, targets = _move_batch(batch, device)
            logits = model(*inputs)
            loss = criterion(logits, targets)
            probability = torch.sigmoid(logits)
            batch_size = int(targets.shape[0])
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size
            labels.extend(int(value) for value in targets.detach().cpu().tolist())
            probabilities.extend(float(value) for value in probability.detach().cpu().tolist())
            sample_ids.extend(batch["sample_ids"])
            pair_ids.extend(batch["pair_ids"])
    if total_samples == 0:
        raise RuntimeError("evaluation data loader is empty")
    return {
        "labels": labels,
        "probabilities": probabilities,
        "sample_ids": sample_ids,
        "pair_ids": pair_ids,
        "BCE": total_loss / total_samples,
    }


def _write_predictions(path, evaluation, threshold):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(suffix=".tmp", prefix=path.name, dir=str(path.parent))
    os.close(descriptor)
    try:
        with open(temporary, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=("sample_id", "pair_id", "label", "probability", "prediction"),
            )
            writer.writeheader()
            for sample_id, pair_id, label, probability in zip(
                evaluation["sample_ids"], evaluation["pair_ids"],
                evaluation["labels"], evaluation["probabilities"],
            ):
                writer.writerow({
                    "sample_id": sample_id,
                    "pair_id": pair_id,
                    "label": label,
                    "probability": "{:.10g}".format(probability),
                    "prediction": int(probability >= threshold),
                })
        os.replace(temporary, str(path))
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def train_one_fold(
    config,
    run_identity,
    split_hashes,
    upstream_commit,
    model,
    train_loader,
    validation_loader,
    test_loader,
    training_class_weights,
    output_directory,
    device,
    resume_path=None,
    amp=False,
    log=None,
    split_sizes=None,
):
    """Train, select on validation only, and evaluate test once."""
    import torch

    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    emit = log or (lambda message: None)
    config_digest = run_config_hash(config, run_identity)
    training = config["training"]
    set_reproducible_seed(run_identity["seed"])
    model = model.to(device)
    criterion = WeightedBCELoss(training_class_weights).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=float(training["lr_factor"]),
        patience=int(training["lr_patience"]),
        min_lr=float(training["min_learning_rate"]),
    )
    amp_enabled = bool(amp and str(device).startswith("cuda") and torch.cuda.is_available())
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    checkpoint_path = output_directory / "best_checkpoint.pt"
    start_epoch = 0
    best_record = None
    stale_epochs = 0
    if resume_path:
        payload = torch.load(str(resume_path), map_location=device)
        validate_checkpoint_identity(
            payload, run_identity["dataset"], run_identity["seed"],
            run_identity["fold"], config_digest,
        )
        model.load_state_dict(payload["model_state_dict"], strict=True)
        optimizer.load_state_dict(payload["optimizer_state_dict"])
        scheduler.load_state_dict(payload["scheduler_state_dict"])
        start_epoch = int(payload["epoch"]) + 1
        best_record = payload.get("best_validation")

    started = time.time()
    for epoch in range(start_epoch, int(training["max_epochs"])):
        model.train()
        train_loss = 0.0
        train_samples = 0
        for batch in train_loader:
            inputs, targets = _move_batch(batch, device)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                logits = model(*inputs)
                loss = criterion(logits, targets)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(training["gradient_clip_norm"]))
            scaler.step(optimizer)
            scaler.update()
            count = int(targets.shape[0])
            train_loss += float(loss.item()) * count
            train_samples += count
        if train_samples == 0:
            raise RuntimeError("training data loader is empty")

        validation = _predict_loader(model, validation_loader, device, criterion)
        validation_metrics = select_validation_threshold(
            validation["labels"], validation["probabilities"], training["threshold_objective"]
        )
        validation_metrics["BCE"] = float(validation["BCE"])
        scheduler.step(validation_metrics["BCE"])
        emit(
            "epoch={} train_bce={:.6f} val_bce={:.6f} val_ba={:.6f} "
            "val_mcc={:.6f} val_auc={:.6f} threshold={:.6f} lr={:.6g}".format(
                epoch + 1, train_loss / train_samples, validation_metrics["BCE"],
                validation_metrics["BA"], validation_metrics["MCC"],
                validation_metrics["AUC"], validation_metrics["threshold"],
                optimizer.param_groups[0]["lr"],
            )
        )
        _atomic_json(output_directory / "runtime_state.json", {
            "last_epoch": epoch + 1,
            "train_bce": train_loss / train_samples,
            "validation": validation_metrics,
        })
        if is_better_checkpoint(validation_metrics, best_record):
            best_record = dict(validation_metrics)
            best_record["epoch"] = epoch + 1
            payload = {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "epoch": epoch,
                "best_validation": best_record,
                "run_identity": dict(run_identity),
                "config": config,
                "config_hash": config_digest,
                "split_hashes": dict(split_hashes),
                "upstream_commit": upstream_commit,
            }
            _atomic_torch_save(checkpoint_path, payload)
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs > int(training["early_stopping_patience"]):
                break

    if best_record is None or not checkpoint_path.exists():
        raise RuntimeError("no validation checkpoint was produced")
    selected = torch.load(str(checkpoint_path), map_location=device)
    validate_checkpoint_identity(
        selected, run_identity["dataset"], run_identity["seed"],
        run_identity["fold"], config_digest,
    )
    model.load_state_dict(selected["model_state_dict"], strict=True)
    threshold = float(selected["best_validation"]["threshold"])
    test_evaluation = _predict_loader(model, test_loader, device, criterion)
    test_metrics = metrics_at_threshold(
        test_evaluation["labels"], test_evaluation["probabilities"], threshold
    )
    test_metrics.update({
        "best_epoch": int(selected["best_validation"]["epoch"]),
        "best_val_metric": float(selected["best_validation"]["BA"]),
        "test_bce": float(test_evaluation["BCE"]),
        "elapsed_seconds": float(time.time() - started),
        "max_cuda_memory_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0,
        "gpu_model": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "config_hash": config_digest,
        "upstream_commit": upstream_commit,
    })
    split_sizes = split_sizes or {}
    test_metrics.update({
        "n_train": int(split_sizes.get("train", 0)),
        "n_val": int(split_sizes.get("validation", 0)),
        "n_test": int(split_sizes.get("test", 0)),
        "train_split_hash": split_hashes.get("train"),
        "validation_split_hash": split_hashes.get("validation"),
        "test_split_hash": split_hashes.get("test"),
    })
    _write_predictions(output_directory / "predictions.csv", test_evaluation, threshold)
    _atomic_json(output_directory / "metrics.json", test_metrics)
    return test_metrics
