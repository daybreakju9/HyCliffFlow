"""Retrain only Thrombin seed 42 five-fold models and save best states."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PACKAGE_MODELS = ("gru", "lstm", "ecfp_mlp")
SETTINGS = ("mmp", "sub")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def complete_fold(directory: Path, args, fold: int, model: str, setting: str) -> bool:
    stem = f"seed_{args.seed}_fold_{fold}"
    checkpoint = directory / f"{stem}_best.pt"
    config_path = directory / f"{stem}_config.json"
    predictions_path = directory / f"{stem}_predictions.csv"
    metrics_path = directory / f"{stem}.csv"
    completion_path = directory / f"{stem}_complete.json"
    files = (checkpoint, config_path, predictions_path, metrics_path)
    if not completion_path.is_file() or not all(path.is_file() for path in files):
        return False
    if any(path.stat().st_size == 0 for path in files):
        return False
    try:
        completion = json.loads(completion_path.read_text(encoding="utf-8"))
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if completion.get("sha256") != {path.name: sha256(path) for path in files}:
        return False
    identity_matches = all(config.get(key) == value for key, value in {
        "target": "thrombin", "model": model, "setting": setting,
        "seed": args.seed, "fold": fold, "status": "complete"}.items())
    training = config.get("training", {})
    options_match = all(training.get(key) == value for key, value in {
        "max_epochs": args.max_epochs, "batch_size": args.batch_size,
        "patience": args.patience, "num_workers": args.num_workers}.items())
    return identity_matches and options_match


def save_checkpoint(path: Path, payload: dict) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp",
                                                  dir=path.parent)
    os.close(descriptor)
    try:
        torch.save(payload, temporary_name)
        os.replace(temporary_name, path)
    finally:
        Path(temporary_name).unlink(missing_ok=True)


def save_completion(directory: Path, stem: str) -> None:
    files = [directory / f"{stem}{suffix}" for suffix in
             ("_best.pt", "_config.json", "_predictions.csv", ".csv")]
    content = {"sha256": {path.name: sha256(path) for path in files}}
    destination = directory / f"{stem}_complete.json"
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{destination.name}.",
                                                  suffix=".tmp", dir=directory)
    os.close(descriptor)
    try:
        Path(temporary_name).write_text(json.dumps(content, indent=2), encoding="utf-8")
        os.replace(temporary_name, destination)
    finally:
        Path(temporary_name).unlink(missing_ok=True)


def run(args) -> None:
    import torch
    from acnet_baseline.data import load_fold
    from acnet_baseline.results import ResultWriter
    from acnet_baseline.training import TrainingConfig, train_fold

    if torch.device(args.device).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA unavailable: {args.device}")
    result_root = Path(args.result_root).resolve()
    writer = ResultWriter(result_root)
    completed = 0
    for model in args.models:
        for setting in args.settings:
            for fold in range(1, 6):
                run_dir = result_root / "thrombin" / f"{model}_{setting}"
                if not args.force and complete_fold(run_dir, args, fold, model, setting):
                    print(f"[SKIP] {model}/{setting} fold {fold}: complete saved result", flush=True)
                    continue
                bundle = load_fold(args.data_dir, args.split_dir, "thrombin", args.seed,
                                   fold, setting=setting, model_name=model)
                if any(row["status"] != "passed" for row in bundle.audit_rows):
                    raise RuntimeError(f"Thrombin split audit failed for fold {fold}")
                print(f"[TRAIN] Thrombin {model}/{setting} seed {args.seed} fold {fold}", flush=True)
                captured = {}

                def capture(model_instance):
                    captured["model_state_dict"] = {
                        key: value.detach().cpu().clone()
                        for key, value in model_instance.state_dict().items()
                    }

                config_options = dict(device=args.device, seed=args.seed, setting=setting,
                                      model_name=model,
                                      max_epochs=args.max_epochs, batch_size=args.batch_size,
                                      patience=args.patience, num_workers=args.num_workers)
                result = train_fold(TrainingConfig(**config_options), bundle,
                                    checkpoint_callback=capture)
                if not captured:
                    raise RuntimeError(f"Best model state was not captured: {model}/{setting}/{fold}")
                writer.write_fold(result, bundle.test, bundle.warnings)
                stem = f"seed_{args.seed}_fold_{fold}"
                save_checkpoint(run_dir / f"{stem}_best.pt", {
                    **captured, "target": "thrombin", "model": model, "setting": setting,
                    "seed": args.seed, "fold": fold, "best_epoch": result.best_epoch,
                    "threshold": result.threshold,
                })
                writer.write_split_audit(bundle.audit_rows)
                save_completion(run_dir, stem)
                completed += 1
                print(f"[SAVED] {model}/{setting} fold {fold}: "
                      f"BA={result.metrics['BA']:.4f}, checkpoint={run_dir / (stem + '_best.pt')}",
                      flush=True)
                del captured, result
                if torch.device(args.device).type == "cuda":
                    torch.cuda.empty_cache()
    writer.write_summary()
    print(f"Saved {completed} newly trained folds under {result_root}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(42,), default=42,
                        help="Only the authorized Thrombin seed 42 is supported")
    parser.add_argument("--models", nargs="+", choices=PACKAGE_MODELS, default=list(PACKAGE_MODELS))
    parser.add_argument("--settings", nargs="+", choices=SETTINGS, default=list(SETTINGS))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--split-dir", type=Path, default=ROOT / "splits")
    parser.add_argument("--result-root", type=Path, default=ROOT / "valid_test" / "trained_results")
    parser.add_argument("--force", action="store_true", help="Retrain even if a complete saved fold exists")
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.max_epochs < 1 or args.patience < 1 or args.num_workers < 0:
        parser.error("batch-size, max-epochs and patience must be positive; num-workers >= 0")
    run(args)


if __name__ == "__main__":
    main()
