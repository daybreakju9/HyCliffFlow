"""Evaluate saved Thrombin folds on complete MOR and MC4R data, without training."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import tempfile
import uuid
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TARGETS = ("mu_opioid_receptor", "melanocortin_receptor_4")
METRICS = ("BA", "TPR", "TNR", "F1", "MCC", "AUC")
PACKAGE_MODELS = ("gru", "lstm", "ecfp_mlp")
SETTINGS = ("mmp", "sub")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_path(root: Path, model: str, setting: str, seed: int, fold: int) -> Path:
    return root / "thrombin" / f"{model}_{setting}" / f"seed_{seed}_fold_{fold}_best.pt"


def checked_config(result_root: Path, model: str, setting: str, seed: int, fold: int):
    path = result_root / "thrombin" / f"{model}_{setting}" / f"seed_{seed}_fold_{fold}_config.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing original fold config: {path}")
    config = json.loads(path.read_text(encoding="utf-8"))
    expected = {"target": "thrombin", "model": model, "setting": setting,
                "seed": seed, "fold": fold, "status": "complete"}
    for field, value in expected.items():
        if config.get(field) != value:
            raise ValueError(f"{path}: {field}={config.get(field)!r}; expected {value!r}")
    threshold = float(config["threshold"])
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError(f"{path}: invalid validation-selected threshold")
    if not isinstance(config.get("training", {}).get("effective_hyperparameters"), dict):
        raise ValueError(f"{path}: missing effective hyperparameters")
    return path, config


def preflight(result_root: Path, checkpoint_root: Path, models, settings, seed: int):
    records = []
    missing = []
    for model in models:
        for setting in settings:
            for fold in range(1, 6):
                config_path, config = checked_config(result_root, model, setting, seed, fold)
                checkpoint = checkpoint_path(checkpoint_root, model, setting, seed, fold)
                if not checkpoint.is_file():
                    missing.append(str(checkpoint))
                saved = result_root / "thrombin" / f"{model}_{setting}" / f"seed_{seed}_fold_{fold}_predictions.csv"
                if not saved.is_file():
                    raise FileNotFoundError(f"Missing original test predictions for replay: {saved}")
                metrics_path = saved.with_name(f"seed_{seed}_fold_{fold}.csv")
                completion_path = saved.with_name(f"seed_{seed}_fold_{fold}_complete.json")
                if not metrics_path.is_file() or not completion_path.is_file():
                    raise FileNotFoundError(f"Missing completed training result: {completion_path}")
                if checkpoint.is_file():
                    completion = json.loads(completion_path.read_text(encoding="utf-8"))
                    files = (checkpoint, config_path, saved, metrics_path)
                    if completion.get("sha256") != {path.name: sha256(path) for path in files}:
                        raise ValueError(f"Incomplete or mixed training files: {completion_path}")
                records.append((model, setting, fold, config_path, config, checkpoint, saved))
    if missing:
        raise FileNotFoundError(
            "Trained weights are missing. CSV/JSON results cannot reconstruct them. "
            "Supply all five original Thrombin best checkpoints per model/setting "
            "under --checkpoint-root with the documented names:\n" + "\n".join(missing)
        )
    return records


def load_state(checkpoint: Path, model_name: str, setting: str, seed: int, fold: int,
               config: dict):
    import torch

    try:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    except TypeError:  # Older PyTorch releases lack weights_only.
        saved = torch.load(checkpoint, map_location="cpu")
    if not isinstance(saved, dict):
        raise ValueError(f"{checkpoint}: expected a state dict or checkpoint dictionary")
    for field, expected in (("model", model_name), ("setting", setting), ("seed", seed), ("fold", fold)):
        if field in saved and saved[field] != expected:
            raise ValueError(f"{checkpoint}: {field} does not match requested fold")
    if saved.get("best_epoch") != config["best_epoch"] or not math.isclose(
        float(saved.get("threshold", float("nan"))), float(config["threshold"]),
        rel_tol=0, abs_tol=1e-12
    ):
        raise ValueError(f"{checkpoint}: best epoch or validation threshold differs from config")
    state = saved.get("model_state_dict", saved.get("state_dict", saved))
    if not isinstance(state, dict) or not state:
        raise ValueError(f"{checkpoint}: no model state dictionary")
    return state


def build_model_and_loader(model_name: str, setting: str, config: dict, device, frame, batch_size: int,
                           *, external: bool):
    from torch.utils.data import DataLoader

    hparams = config["training"]["effective_hyperparameters"]
    if model_name == "ecfp_mlp":
        from acnet_baseline.data import ECFPPairDataset
        from acnet_baseline.models import ECFPMLP

        model = ECFPMLP(n_bits=int(hparams["n_bits"]),
                        hidden_layers=tuple(hparams["dnn_layers"]),
                        dropout=float(hparams["drop_rate"])).to(device)
        dataset = ECFPPairDataset(frame, setting, radius=int(hparams["radius"]),
                                  n_bits=int(hparams["n_bits"]))
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                            drop_last=False, num_workers=0)
        return model, loader, {}

    from acnet_baseline.data import PairDataset, SmilesTokenizer, input_columns
    from acnet_baseline.models import build_model
    from acnet_baseline.config import RecurrentModelHyperparameters

    hparams = RecurrentModelHyperparameters(
        **{**hparams, "dnn_layers": tuple(hparams["dnn_layers"])}
    )
    model = build_model(model_name, hparams, device, setting=setting)
    saved_lengths = config["training"]["sequence_lengths"]
    lengths = {}
    for column in input_columns(setting):
        length = int(saved_lengths[column])
        if external:
            length = max(length, int(frame[column].astype(str).str.len().max()))
        lengths[column] = length
    tokenizers = tuple(SmilesTokenizer(lengths[column], setting=setting)
                       for column in input_columns(setting))
    loader = DataLoader(PairDataset(frame, setting, tokenizers), batch_size=batch_size,
                        shuffle=False, drop_last=False, num_workers=0)
    return model, loader, lengths


def predict(model, loader):
    import torch

    model.eval()
    device = next(model.parameters()).device
    labels, probabilities, ids = [], [], []
    with torch.no_grad():
        for inputs, batch_labels, batch_ids in loader:
            if isinstance(inputs, torch.Tensor):
                inputs = inputs.to(device)
            output = model(inputs)
            if output.ndim != 2 or output.shape[1] != 2:
                raise RuntimeError(f"Expected [batch, 2] probabilities, got {tuple(output.shape)}")
            labels.extend(batch_labels.tolist())
            probabilities.extend(output[:, 1].detach().cpu().tolist())
            ids.extend(batch_ids.tolist())
    if not probabilities or not all(math.isfinite(p) and 0 <= p <= 1 for p in probabilities):
        raise RuntimeError("Model returned empty or invalid probabilities")
    return labels, probabilities, ids


def replay_saved_test(saved_path: Path, labels, probabilities, ids, tolerance: float = 1e-4):
    import pandas as pd

    saved = pd.read_csv(saved_path)
    if len(saved) != len(ids) or saved["sample_id"].tolist() != ids or saved["label"].tolist() != labels:
        raise RuntimeError(f"Original Thrombin test IDs or labels differ: {saved_path}")
    difference = max(abs(float(old) - new) for old, new in zip(saved["probability"], probabilities))
    if not math.isfinite(difference) or difference > tolerance:
        raise RuntimeError(
            f"Original Thrombin test replay differs by {difference:.6g} (> {tolerance}); "
            f"check checkpoint identity, model code, and dependencies: {saved_path}"
        )
    return difference


def read_external(data_dir: Path, target: str):
    import pandas as pd

    path = data_dir / f"{target}_mmps.csv"
    frame = pd.read_csv(path)
    required = {"molregno1", "molregno2", "label", "smiles1", "smiles2",
                "core", "substituent1", "substituent2"}
    if frame.empty or not required.issubset(frame.columns):
        raise ValueError(f"{path}: empty or missing columns {sorted(required - set(frame.columns))}")
    if frame[list(required - {"label", "molregno1", "molregno2"})].isna().any().any():
        raise ValueError(f"{path}: missing molecular input")
    if set(frame["label"].dropna().unique()) != {0, 1} or frame["label"].isna().any():
        raise ValueError(f"{path}: labels must contain both binary classes")
    frame.insert(0, "sample_id", range(len(frame)))
    return frame, path


def metric_row(labels, probabilities, threshold):
    from acnet_baseline.metrics import compute_metrics

    values = compute_metrics(labels, probabilities, threshold)
    return {"BA": values["BA"], "TPR": values["Recall"],
            "TNR": values["Specificity"], "F1": values["F1"],
            "MCC": values["MCC"], "AUC": values["ROC-AUC"]}


def run(args):
    import pandas as pd
    import torch
    from acnet_baseline.data import load_fold

    result_root = Path(args.result_root).resolve()
    checkpoint_root = Path(args.checkpoint_root).resolve()
    data_dir = Path(args.data_dir).resolve()
    split_dir = Path(args.split_dir).resolve()
    records = preflight(result_root, checkpoint_root, args.models, args.settings, args.seed)
    if args.preflight_only:
        print(f"Preflight passed: {len(records)} checkpoint paths, configs and replay CSVs found")
        return
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA unavailable: {device}")
    targets = {target: read_external(data_dir, target) for target in TARGETS}
    metrics, predictions, replays, manifest = [], [], [], []
    for model_name, setting, fold, config_path, config, checkpoint, saved in records:
        state = load_state(checkpoint, model_name, setting, args.seed, fold, config)
        bundle = load_fold(data_dir, split_dir, "thrombin", args.seed, fold,
                           setting=setting, model_name=model_name)
        net, replay_loader, _ = build_model_and_loader(
            model_name, setting, config, device, bundle.test, args.batch_size, external=False)
        net.load_state_dict(state, strict=True)
        net.eval()
        labels, probs, ids = predict(net, replay_loader)
        difference = replay_saved_test(saved, labels, probs, ids)
        replays.append({"model": model_name, "setting": setting, "seed": args.seed,
                        "fold": fold, "n": len(ids), "max_absolute_difference": difference})
        for target, (frame, data_path) in targets.items():
            # Keep the trained weights; only extend padding to fit longer external SMILES.
            net, loader, lengths = build_model_and_loader(
                model_name, setting, config, device, frame, args.batch_size, external=True)
            net.load_state_dict(state, strict=True)
            net.eval()
            labels, probs, ids = predict(net, loader)
            if ids != frame["sample_id"].tolist() or labels != frame["label"].tolist():
                raise RuntimeError(f"External sample order changed for {target}")
            threshold = float(config["threshold"])
            metrics.append({"model": model_name, "setting": setting, "source": "thrombin",
                            "target": target, "seed": args.seed, "fold": fold, "n": len(ids),
                            "threshold": threshold, **metric_row(labels, probs, threshold)})
            predictions.extend({"model": model_name, "setting": setting, "target": target,
                                "seed": args.seed, "fold": fold, "sample_id": sample_id,
                                "molregno1": int(pair1), "molregno2": int(pair2), "label": label,
                                "probability": probability, "threshold": threshold,
                                "prediction": int(probability >= threshold)}
                               for sample_id, pair1, pair2, label, probability in zip(
                                   ids, frame["molregno1"], frame["molregno2"], labels, probs))
            manifest.append({"model": model_name, "setting": setting, "target": target,
                             "seed": args.seed, "fold": fold, "checkpoint": str(checkpoint),
                             "checkpoint_sha256": sha256(checkpoint), "config": str(config_path),
                             "config_sha256": sha256(config_path), "data": str(data_path),
                             "data_sha256": sha256(data_path), "threshold_source": "thrombin_validation",
                             "external_sequence_lengths": lengths})
            print(f"{model_name}/{setting} fold {fold} -> {target}: BA={metrics[-1]['BA']:.4f}", flush=True)
        del net, state
        if device.type == "cuda":
            torch.cuda.empty_cache()
    fold_frame = pd.DataFrame(metrics)
    summary = fold_frame.groupby(["model", "setting", "source", "target", "seed"], sort=False)
    summary_frame = summary.agg(folds=("fold", "nunique"), n=("n", "first")).reset_index()
    for name in METRICS:
        summary_frame[f"{name}_mean"] = summary[name].mean().to_numpy()
        summary_frame[f"{name}_std"] = summary[name].std(ddof=1).to_numpy()
    destination = Path(args.output_dir).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{destination.name}.staging_", dir=destination.parent) as temporary:
        staging = Path(temporary)
        fold_frame.to_csv(staging / "fold_metrics.csv", index=False)
        summary_frame.to_csv(staging / "summary_metrics.csv", index=False)
        pd.DataFrame(predictions).to_csv(staging / "predictions.csv", index=False)
        pd.DataFrame(replays).to_csv(staging / "thrombin_replay.csv", index=False)
        (staging / "run_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        backup = None
        if destination.exists():
            backup = destination.with_name(f"{destination.name}.previous_{uuid.uuid4().hex[:8]}")
            destination.rename(backup)
        try:
            staging.rename(destination)
        except Exception:
            if backup is not None:
                backup.rename(destination)
            raise
    print(f"Saved {len(fold_frame)} independent test rows in {destination}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--models", nargs="+", choices=PACKAGE_MODELS, default=list(PACKAGE_MODELS))
    parser.add_argument("--settings", nargs="+", choices=SETTINGS, default=list(SETTINGS))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--split-dir", type=Path, default=ROOT / "splits")
    parser.add_argument("--result-root", type=Path,
                        default=ROOT / "valid_test" / "trained_results")
    parser.add_argument("--checkpoint-root", type=Path,
                        default=ROOT / "valid_test" / "trained_results")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.output_dir is None:
        args.output_dir = ROOT / "valid_test" / "output" / f"seed_{args.seed}"
    run(args)


if __name__ == "__main__":
    main()
