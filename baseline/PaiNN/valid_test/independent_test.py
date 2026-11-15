"""Inference-only cross-target evaluation of five Thrombin PaiNN checkpoints."""

import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from painn_baseline.data import (ConformerIndex, PairDataset, collate_pairs,
                                 file_sha256, load_source_rows)
from painn_baseline.metrics import metrics_at_threshold
from painn_baseline.model import build_model, move_molecule_batch
from painn_baseline.training import run_config_hash, validate_checkpoint_identity

SOURCE = "thrombin"
TARGETS = ("mu_opioid_receptor", "melanocortin_receptor_4")
METRICS = ("BA", "TPR", "TNR", "F1", "MCC", "AUC")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--results-root", type=Path, default=ROOT / "results" / "PaiNN")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--preflight-only", action="store_true")
    return parser.parse_args(argv)


def checkpoint_paths(results_root, seed):
    paths = []
    for fold in range(1, 6):
        folder = results_root / SOURCE / "seed_{}".format(seed) / "fold_{}".format(fold)
        paths.append((fold, folder / "best_checkpoint.pt", folder / "config.json",
                      folder / "metrics.json"))
    return paths


def preflight(args):
    if args.batch_size <= 0 or args.num_workers < 0:
        raise ValueError("batch-size must be positive and num-workers nonnegative")
    folders = checkpoint_paths(args.results_root, args.seed)
    for _, *paths in folders:
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(path)
    for target in TARGETS:
        path = args.data_root / "{}_mmps.csv".format(target)
        if not path.is_file():
            raise FileNotFoundError(path)
    return folders


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_checkpoint(path, config_path, metrics_path, seed, fold):
    import torch

    payload = torch.load(str(path), map_location="cpu")
    record = json.loads(config_path.read_text(encoding="utf-8"))
    config = record["config"]
    identity = {"dataset": SOURCE, "seed": seed, "fold": fold,
                "smoke_test": False}
    digest = run_config_hash(config, identity)
    validate_checkpoint_identity(payload, SOURCE, seed, fold, digest)
    if record["run_identity"] != identity or record["config_hash"] != digest:
        raise ValueError("config.json identity/hash mismatch: {}".format(config_path))
    if payload["config"] != config:
        raise ValueError("checkpoint configuration differs from config.json: {}".format(path))
    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
    threshold = float(payload["best_validation"]["threshold"])
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("invalid validation threshold: {}".format(path))
    if not math.isclose(threshold, float(saved["threshold"]), abs_tol=1e-12):
        raise ValueError("checkpoint and metrics.json thresholds disagree: {}".format(path))
    if int(payload["best_validation"]["epoch"]) != int(saved["best_epoch"]):
        raise ValueError("checkpoint and metrics.json best epochs disagree: {}".format(path))
    return payload, config, threshold


def predict(model, loader, device):
    import torch

    labels, probabilities, sample_ids, pair_ids = [], [], [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            first = move_molecule_batch(batch["molecule1"], device)
            second = move_molecule_batch(batch["molecule2"], device)
            scores = torch.sigmoid(model(first, second)).cpu().tolist()
            probabilities.extend(float(value) for value in scores)
            labels.extend(int(value) for value in batch["labels"].tolist())
            sample_ids.extend(int(value) for value in batch["sample_ids"])
            pair_ids.extend(batch["pair_ids"])
    if not labels:
        raise ValueError("empty evaluation dataset")
    return labels, probabilities, sample_ids, pair_ids


def write_csv(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    args = parse_args(argv)
    paths = preflight(args)
    if args.preflight_only:
        print("Preflight OK: five checkpoints/configs/metrics and two target CSVs exist.")
        return 0

    import torch
    from torch.utils.data import DataLoader

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    output = args.output_dir or ROOT / "valid_test" / "output" / "seed_{}".format(args.seed)
    # Load metadata and all weights before writing any output.
    checkpoints = []
    for fold, path, config_path, metrics_path in paths:
        payload, config, threshold = load_checkpoint(
            path, config_path, metrics_path, args.seed, fold)
        checkpoints.append((fold, path, payload, config, threshold))
    cache_dirs = {config["data"]["conformer_cache_dir"] for _, _, _, config, _ in checkpoints}
    if len(cache_dirs) != 1:
        raise ValueError("five folds use different conformer caches")
    cache_dir = Path(next(iter(cache_dirs)))
    if not cache_dir.is_absolute():
        cache_dir = ROOT / cache_dir
    conformers = ConformerIndex.from_directory(cache_dir)

    source_rows = load_source_rows(args.data_root / "thrombin_mmps.csv")
    source_smiles = {row[key] for row in source_rows for key in ("smiles1", "smiles2")}
    target_rows = {}
    audit = []
    for target in TARGETS:
        path = args.data_root / "{}_mmps.csv".format(target)
        rows = load_source_rows(path)
        missing = {row[key] for row in rows for key in ("smiles1", "smiles2")
                   if not conformers.contains_exact(row[key])}
        if missing:
            raise ValueError("{} has {} molecules without exact cached conformers".format(target, len(missing)))
        target_rows[target] = rows
        smiles = {row[key] for row in rows for key in ("smiles1", "smiles2")}
        audit.append({"target": target, "rows": len(rows),
                      "positive": sum(row["label"] for row in rows),
                      "negative": sum(1 - row["label"] for row in rows),
                      "source_smiles_overlap": len(source_smiles & smiles),
                      "csv_sha256": file_sha256(path)})

    fold_rows, prediction_rows, manifest = [], [], []
    for fold, path, payload, config, threshold in checkpoints:
        model = build_model(config)
        model.load_state_dict(payload["model_state_dict"], strict=True)
        model.to(device)
        cutoff = float(config["model"]["cutoff"])
        for target in TARGETS:
            rows = target_rows[target]
            dataset = PairDataset(rows, range(len(rows)), target, conformers)
            loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                                num_workers=args.num_workers,
                                collate_fn=partial(collate_pairs, cutoff=cutoff))
            labels, scores, ids, pairs = predict(model, loader, device)
            if ids != list(range(len(rows))):
                raise ValueError("prediction row order differs from target CSV")
            result = metrics_at_threshold(labels, scores, threshold)
            fold_rows.append({"source": SOURCE, "target": target, "seed": args.seed,
                              "fold": fold, "n_test": len(rows),
                              **{key: result[key] for key in METRICS},
                              "threshold": threshold})
            prediction_rows.extend(
                {"target": target, "seed": args.seed, "fold": fold, "row_id": row_id,
                 "pair_id": pair, "label": label, "probability": score,
                 "threshold": threshold, "prediction": int(score >= threshold)}
                for label, score, row_id, pair in zip(labels, scores, ids, pairs))
            print("fold={} target={} BA={:.4f} AUC={:.4f}".format(
                fold, target, result["BA"], result["AUC"]), flush=True)
        manifest.append({"fold": fold, "checkpoint": str(path.resolve()),
                         "checkpoint_sha256": sha256(path), "threshold": threshold,
                         "threshold_source": "checkpoint.best_validation.threshold",
                         "config_hash": payload["config_hash"]})
        del model

    summary = []
    for target in TARGETS:
        selected = [row for row in fold_rows if row["target"] == target]
        entry = {"source": SOURCE, "target": target, "seed": args.seed,
                 "folds": len(selected), "n_test_per_fold": selected[0]["n_test"]}
        for metric in METRICS:
            values = [row[metric] for row in selected]
            entry[metric + "_mean"] = statistics.mean(values)
            entry[metric + "_std"] = statistics.stdev(values)
        summary.append(entry)

    write_csv(output / "fold_metrics.csv", fold_rows,
              ["source", "target", "seed", "fold", "n_test", *METRICS, "threshold"])
    write_csv(output / "summary_metrics.csv", summary,
              ["source", "target", "seed", "folds", "n_test_per_fold",
               *[metric + suffix for metric in METRICS for suffix in ("_mean", "_std")]])
    write_csv(output / "predictions.csv", prediction_rows,
              ["target", "seed", "fold", "row_id", "pair_id", "label",
               "probability", "threshold", "prediction"])
    write_csv(output / "dataset_audit.csv", audit,
              ["target", "rows", "positive", "negative", "source_smiles_overlap", "csv_sha256"])
    (output / "run_manifest.json").write_text(json.dumps({
        "source": SOURCE, "seed": args.seed, "targets": TARGETS, "checkpoints": manifest,
        "metrics": METRICS, "threshold_policy": "source validation threshold, unchanged",
        "aggregation": "mean and sample standard deviation over five folds",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Results: {}".format(output))
    return 0


if __name__ == "__main__":
    sys.exit(main())
