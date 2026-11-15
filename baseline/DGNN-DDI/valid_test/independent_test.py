"""Evaluate saved Thrombin five-fold checkpoints on complete MOR and MC4R datasets."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import RDLogger

from valid_test.scatter_compat import ensure_scatter_available

ensure_scatter_available()

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from args import DATASETS
from dataset import load_pair_frame, load_shared_folds, make_loader
from main import resolve_device
from utils.metrics import compute_binary_metrics
from utils.train import load_checkpoint, predict_loader

METRICS = {"BA": "balanced_accuracy", "TPR": "tpr", "TNR": "tnr",
           "F1": "f1", "MCC": "mcc", "AUC": "roc_auc"}
EXTERNAL_TARGETS = ("mu_opioid_receptor", "melanocortin_receptor_4")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_paths(root, model, seed):
    run_dir = Path(root) / model.upper() / "thrombin" / f"seed_{seed}"
    paths = [run_dir / f"fold_{fold}" / "best_model.pt" for fold in range(1, 6)]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing Thrombin five-fold checkpoint(s): " + ", ".join(missing))
    config_path = run_dir / "config.json"
    if config_path.is_file():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if (config.get("model") != model or config.get("dataset_name") != "thrombin"
                or int(config.get("seed", -1)) != seed):
            raise ValueError(f"checkpoint run config does not match model/target/seed: {config_path}")
    return paths


def audit_replay(saved, rows, labels, probabilities, tolerance=1e-4):
    """Compare current checkpoint output with the original held-out T fold."""
    expected = saved.sort_values("row_index").reset_index(drop=True)
    if (not np.array_equal(expected.row_index.to_numpy(), rows)
            or not np.array_equal(expected.label.to_numpy(dtype=int), labels.astype(int))):
        raise ValueError("Thrombin replay row index or label differs from saved predictions")
    old = expected.probability.to_numpy(dtype=float)
    if not np.all(np.isfinite(probabilities)) or not np.allclose(old, probabilities, atol=tolerance, rtol=0):
        difference = float(np.max(np.abs(old - probabilities))) if len(old) == len(probabilities) else float("nan")
        raise ValueError(f"Thrombin replay probability differs from saved predictions; max_abs_diff={difference}")
    if not np.array_equal((old >= 0.5), (probabilities >= 0.5)):
        raise ValueError("Thrombin replay prediction differs from saved predictions at threshold 0.5")
    return float(np.max(np.abs(old - probabilities)))


def summarize_metrics(frame):
    rows = []
    for (model, target), group in frame.groupby(["model", "target"], sort=True):
        if set(group.fold.astype(int)) != set(range(1, 6)) or len(group) != 5:
            raise ValueError(f"expected exactly five folds for {model}/{target}")
        row = {"model": model, "target": target, "folds": 5}
        for metric in METRICS:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_std"] = float(group[metric].std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


def overlap_audit(source, external):
    columns = ("molregno1", "molregno2")
    source_ids = set(source[list(columns)].astype(str).to_numpy().ravel())
    external_ids = set(external[list(columns)].astype(str).to_numpy().ravel())
    source_pairs = {tuple(sorted(pair)) for pair in source[list(columns)].astype(str).itertuples(index=False, name=None)}
    external_pairs = [tuple(sorted(pair)) for pair in external[list(columns)].astype(str).itertuples(index=False, name=None)]
    return {"shared_compounds": len(source_ids & external_ids),
            "shared_pair_rows": sum(pair in source_pairs for pair in external_pairs)}


def run(args):
    RDLogger.DisableLog("rdApp.warning")
    device = resolve_device(args.device)
    paths = {model: checkpoint_paths(args.checkpoint_root, model, args.seed) for model in args.models}
    data_paths = {target: Path(args.data_dir) / DATASETS[target]
                  for target in ("thrombin", *EXTERNAL_TARGETS)}
    frames = {target: load_pair_frame(path) for target, path in data_paths.items()}
    folds, _, _, _, _ = load_shared_folds(frames["thrombin"], "thrombin", args.seed,
                                          split_dir=args.split_dir, source_path=data_paths["thrombin"])
    dataset_audit = []
    for target in EXTERNAL_TARGETS:
        frame = frames[target]
        dataset_audit.append({"target": target, "rows": len(frame),
                              "positive": int(frame.label.sum()), "negative": int((1-frame.label).sum()),
                              "source_sha256": sha256(data_paths[target]),
                              **overlap_audit(frames["thrombin"], frame)})

    fold_results, predictions, replay, checkpoint_hashes = [], [], [], {}
    for model_type in args.models:
        loaders = {target: make_loader(frames[target], args.batch_size,
                                      num_workers=args.num_workers, model_type=model_type)
                   for target in EXTERNAL_TARGETS}
        for fold, path in enumerate(paths[model_type], start=1):
            print(f"Replaying Thrombin: {model_type.upper()} fold {fold}", flush=True)
            model, payload = load_checkpoint(path, device)
            if payload.get("model_config", {}).get("model_type", "mmp") != model_type:
                raise ValueError(f"checkpoint model type mismatch: {path}")
            model.to(device)
            checkpoint_hashes[str(path.resolve())] = sha256(path)
            source_test = frames["thrombin"].iloc[folds[fold - 1].test_indices].copy()
            source_loader = make_loader(source_test, args.batch_size, num_workers=args.num_workers,
                                        model_type=model_type)
            rows, labels, probs = predict_loader(model, source_loader, device)
            saved = pd.read_csv(path.parent / "predictions.csv")
            difference = audit_replay(saved, rows, labels, probs)
            replay.append({"model": model_type, "fold": fold, "rows": len(rows),
                           "max_probability_difference": difference, "status": "matched"})
            for target in EXTERNAL_TARGETS:
                print(f"Independent test: {model_type.upper()} fold {fold} -> {target}", flush=True)
                rows, labels, probs = predict_loader(model, loaders[target], device)
                if not np.array_equal(rows, np.arange(len(frames[target]))) or not np.isfinite(probs).all():
                    raise ValueError(f"invalid external predictions: {model_type}/{target}/fold_{fold}")
                scores = compute_binary_metrics(labels.astype(int), probs)
                fold_results.append({"model": model_type, "target": target, "fold": fold,
                                     "n": len(rows), **{name: scores[key] for name, key in METRICS.items()}})
                predictions.append(pd.DataFrame({"model": model_type, "target": target,
                                                  "fold": fold, "row_index": rows,
                                                  "label": labels.astype(int), "probability": probs,
                                                  "prediction": (probs >= 0.5).astype(int)}))
            del model, payload

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    metrics_frame = pd.DataFrame(fold_results)
    metrics_frame.to_csv(output / "fold_metrics.csv", index=False)
    summarize_metrics(metrics_frame).to_csv(output / "summary_metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(output / "predictions.csv", index=False)
    pd.DataFrame(replay).to_csv(output / "thrombin_replay.csv", index=False)
    pd.DataFrame(dataset_audit).to_csv(output / "dataset_audit.csv", index=False)
    manifest = {"seed": args.seed, "source_target": "thrombin", "external_targets": list(EXTERNAL_TARGETS),
                "models": args.models, "threshold": 0.5, "batch_size": args.batch_size,
                "device": str(device), "metric_definition": METRICS,
                "checkpoint_sha256": checkpoint_hashes,
                "data_sha256": {target: sha256(path) for target, path in data_paths.items()},
                "compatibility_check": "original Thrombin held-out fold predictions reproduced before external inference"}
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(summarize_metrics(metrics_frame).to_string(index=False), flush=True)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=("mmp", "sub"), default=["mmp", "sub"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-root", type=Path, default=REPO_ROOT / "results" / "dgnn_ddi")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--split-dir", type=Path, default=REPO_ROOT / "splits")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "valid_test" / "output" / "seed_42")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
