"""Structured logs, failure reports, and experiment completeness summaries."""

import csv
import json
import math
import os
import platform
import statistics
import sys
import tempfile
import traceback
from datetime import datetime, timezone
from pathlib import Path

from painn_baseline.config import model_variant


REQUIRED_METRICS = ("BA", "TPR", "TNR", "F1", "MCC", "AUC")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json_atomic(path, payload):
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


class RunLogger:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, message):
        line = "{} {}".format(utc_now(), message)
        print(line, flush=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def runtime_environment():
    details = {
        "timestamp_utc": utc_now(),
        "platform": platform.platform(),
        "python": sys.version,
        "argv": list(sys.argv),
        "cwd": os.getcwd(),
    }
    try:
        import torch
        details.update({
            "torch": torch.__version__,
            "cuda_version": torch.version.cuda,
            "cuda_available": bool(torch.cuda.is_available()),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "max_cuda_memory_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0,
        })
    except Exception as exc:
        details["torch_error"] = "{}: {}".format(type(exc).__name__, exc)
    try:
        import rdkit
        details["rdkit"] = rdkit.__version__
    except Exception as exc:
        details["rdkit_error"] = "{}: {}".format(type(exc).__name__, exc)
    return details


def build_failure_report(exception, run_identity, config=None, epoch=None, environment=None):
    formatted = "".join(traceback.TracebackException.from_exception(exception).format())
    return {
        "status": "failed",
        "timestamp_utc": utc_now(),
        "exception_type": type(exception).__name__,
        "exception_message": str(exception),
        "traceback": formatted,
        "run_identity": dict(run_identity),
        "last_epoch": epoch,
        "config": config,
        "environment": environment or {
            "platform": platform.platform(), "python": sys.version,
            "argv": list(sys.argv), "cwd": os.getcwd(),
        },
    }


def write_failure(path, exception, run_identity, config=None, epoch=None, environment=None):
    report = build_failure_report(exception, run_identity, config, epoch, environment)
    write_json_atomic(path, report)
    return report


def _run_directory(root, dataset, seed, fold):
    return Path(root) / dataset / "seed_{}".format(seed) / "fold_{}".format(fold)


def collect_run_status(root, config):
    completed = []
    failed = []
    missing = []
    invalid = []
    stale_failures = []
    for dataset in config["experiment"]["datasets"]:
        for seed in config["experiment"]["seeds"]:
            for fold in config["experiment"]["folds"]:
                identity = {"dataset": dataset, "seed": int(seed), "fold": int(fold)}
                directory = _run_directory(root, dataset, seed, fold)
                metrics_path = directory / "metrics.json"
                failure_path = directory / "failure.json"
                if metrics_path.exists():
                    try:
                        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                        missing_metrics = [key for key in REQUIRED_METRICS if key not in metrics]
                        nonfinite = [
                            key for key in REQUIRED_METRICS
                            if key in metrics and not math.isfinite(float(metrics[key]))
                        ]
                        if missing_metrics or nonfinite:
                            invalid.append({
                                **identity,
                                "missing_metrics": missing_metrics,
                                "nonfinite_metrics": nonfinite,
                            })
                        else:
                            completed.append(identity)
                            if failure_path.exists():
                                stale_failures.append(identity)
                    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
                        invalid.append({**identity, "metrics_error": str(exc)})
                elif failure_path.exists():
                    failed.append(identity)
                else:
                    missing.append(identity)
    expected = sum(
        1
        for _ in config["experiment"]["datasets"]
        for _ in config["experiment"]["seeds"]
        for _ in config["experiment"]["folds"]
    )
    return {
        "expected_runs": expected,
        "completed_runs": len(completed),
        "failed_runs": len(failed),
        "missing_runs": len(missing),
        "invalid_runs": len(invalid),
        "duplicate_runs": 0,
        "completed": completed,
        "failed": failed,
        "missing": missing,
        "invalid": invalid,
        "stale_failure_files": stale_failures,
        "all_complete": len(completed) == expected and not failed and not missing and not invalid,
    }


def write_run_status(root, config):
    status = collect_run_status(root, config)
    root = Path(root)
    write_json_atomic(root / "PaiNN_run_status.json", status)
    lines = [
        "# PaiNN Run Status", "",
        "- Expected runs: {}".format(status["expected_runs"]),
        "- Completed runs: {}".format(status["completed_runs"]),
        "- Failed runs: {}".format(status["failed_runs"]),
        "- Missing runs: {}".format(status["missing_runs"]),
        "- Invalid runs: {}".format(status["invalid_runs"]),
        "- All complete: {}".format(status["all_complete"]), "",
    ]
    for category in ("failed", "missing", "invalid"):
        lines.append("## {}".format(category.title()))
        lines.append("")
        entries = status[category]
        if entries:
            lines.extend("- `{}`".format(json.dumps(item, sort_keys=True)) for item in entries)
        else:
            lines.append("- None")
        lines.append("")
    (root / "PAINN_RUN_STATUS.md").write_text("\n".join(lines), encoding="utf-8")
    return status


def write_summary(root, config, upstream_commit):
    root = Path(root)
    model_label = "PaiNN_SUB" if model_variant(config) == "sub" else "PaiNN"
    rows = []
    for dataset in config["experiment"]["datasets"]:
        for seed in config["experiment"]["seeds"]:
            for fold in config["experiment"]["folds"]:
                path = _run_directory(root, dataset, seed, fold) / "metrics.json"
                if not path.exists():
                    continue
                metrics = json.loads(path.read_text(encoding="utf-8"))
                row = {"dataset": dataset, "seed": seed, "fold": fold}
                row.update(metrics)
                row.setdefault("upstream_commit", upstream_commit)
                rows.append(row)
    fieldnames = [
        "dataset", "seed", "fold", "BA", "TPR", "TNR", "F1", "MCC", "AUC",
        "best_epoch", "best_val_metric", "n_train", "n_val", "n_test",
        "upstream_commit", "config_hash", "train_split_hash", "validation_split_hash",
        "test_split_hash",
    ]
    csv_path = root / "PaiNN_summary.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    markdown = [
        "# PaiNN Summary", "",
        "| Dataset | Model | BA | TPR | TNR | F1 | MCC | AUC | Runs |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset in config["experiment"]["datasets"]:
        selected = [row for row in rows if row["dataset"] == dataset]
        values = []
        for metric in REQUIRED_METRICS:
            numbers = [float(row[metric]) for row in selected if metric in row]
            if not numbers:
                values.append("N/A")
            elif len(numbers) == 1:
                values.append("{:.4f}±0.0000".format(numbers[0]))
            else:
                values.append("{:.4f}±{:.4f}".format(statistics.mean(numbers), statistics.stdev(numbers)))
        markdown.append(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                dataset, model_label, *values, len(selected)
            )
        )
    (root / "PaiNN_summary.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    return rows
