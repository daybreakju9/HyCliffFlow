from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

from baseline.metrics import METRIC_NAMES


PREDICTION_COLUMNS = ("row_id", "y_true", "y_pred", "y_score")


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def run_directory(
    result_dir: str | Path, target: str, model: str, seed: int, fold: int
) -> Path:
    return Path(result_dir) / target / model / f"seed_{int(seed)}" / f"fold_{int(fold)}"


def save_run_outputs(
    result_dir: str | Path,
    target: str,
    model: str,
    seed: int,
    fold: int,
    metrics: dict[str, float],
    predictions: pd.DataFrame,
    metadata: dict | None = None,
) -> Path:
    missing_metrics = set(METRIC_NAMES).difference(metrics)
    if missing_metrics:
        raise ValueError(f"metrics are missing: {sorted(missing_metrics)}")
    if tuple(predictions.columns) != PREDICTION_COLUMNS:
        raise ValueError(f"predictions columns must be {PREDICTION_COLUMNS}")
    output = run_directory(result_dir, target, model, seed, fold)
    output.mkdir(parents=True, exist_ok=True)
    record = {
        "target": target,
        "model": model,
        "seed": int(seed),
        "fold": int(fold),
        **{name: float(metrics[name]) for name in METRIC_NAMES},
    }
    if metadata:
        record.update(metadata)
    pd.DataFrame([record]).to_csv(output / "metrics.csv", index=False)
    predictions.to_csv(output / "predictions.csv", index=False)
    return output


def save_parameters(path: str | Path, parameters: dict) -> None:
    Path(path).write_text(json.dumps(parameters, indent=2, sort_keys=True), encoding="utf-8")


def summarize_results(result_dir: str | Path, expected_runs: int = 15) -> pd.DataFrame:
    root = Path(result_dir)
    frames = []
    for path in root.glob("*/*/seed_*/fold_*/metrics.csv"):
        frames.append(pd.read_csv(path))
    if not frames:
        columns = ["target", "model", "num_runs", "complete"]
        for metric in METRIC_NAMES:
            columns.extend([f"{metric}_mean", f"{metric}_std", f"{metric}_mean_std"])
        summary = pd.DataFrame(columns=columns)
        summary.to_csv(root / "results_summary.csv", index=False)
        return summary

    runs = pd.concat(frames, ignore_index=True)
    records = []
    for (target, model), group in runs.groupby(["target", "model"], sort=True):
        record = {
            "target": target,
            "model": model,
            "num_runs": int(len(group)),
            "complete": bool(len(group) == expected_runs),
        }
        for metric in METRIC_NAMES:
            mean = float(group[metric].mean())
            std = float(group[metric].std(ddof=1)) if len(group) > 1 else 0.0
            record[f"{metric}_mean"] = mean
            record[f"{metric}_std"] = std
            record[f"{metric}_mean_std"] = f"{mean:.6f} ± {std:.6f}"
        records.append(record)
    summary = pd.DataFrame.from_records(records)
    summary.to_csv(root / "results_summary.csv", index=False)
    return summary


def summarize_matched_results(result_dir: str | Path) -> pd.DataFrame:
    root = Path(result_dir)
    records = []
    symmetry_frames = []
    for path in root.glob("*/*/seed_*/fold_*/metrics.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("status") == "completed" and all(name in payload for name in METRIC_NAMES):
            records.append(payload)
        symmetry_path = path.parent / "symmetry_audit.csv"
        if symmetry_path.is_file():
            frame = pd.read_csv(symmetry_path)
            frame.insert(0, "fold", payload.get("fold"))
            frame.insert(0, "seed", payload.get("seed"))
            frame.insert(0, "target", payload.get("target"))
            frame.insert(0, "model", payload.get("model"))
            symmetry_frames.append(frame)
    columns = ["Model", "Target", "num_runs", "complete", *METRIC_NAMES]
    summary_records = []
    if records:
        runs = pd.DataFrame(records)
        expected = {(seed, fold) for seed in (42, 0, 2026) for fold in range(1, 6)}
        for (model, target), group in runs.groupby(["model", "target"], sort=True):
            keys = set(zip(group["seed"].astype(int), group["fold"].astype(int)))
            row = {
                "Model": model,
                "Target": target,
                "num_runs": len(group),
                "complete": len(group) == 15 and keys == expected,
            }
            for metric in METRIC_NAMES:
                mean = float(group[metric].mean())
                std = float(group[metric].std(ddof=1)) if len(group) > 1 else 0.0
                row[metric] = f"{mean:.6f} ± {std:.6f}"
            summary_records.append(row)
    summary = pd.DataFrame(summary_records, columns=columns)
    root.mkdir(parents=True, exist_ok=True)
    _atomic_csv(summary, root / "summary.csv")
    markdown = "| " + " | ".join(columns) + " |\n"
    markdown += "| " + " | ".join("---" for _ in columns) + " |\n"
    for row in summary.itertuples(index=False, name=None):
        markdown += "| " + " | ".join(str(value) for value in row) + " |\n"
    markdown_path = root / "summary.md"
    temporary_markdown = markdown_path.with_name(f".{markdown_path.name}.{os.getpid()}.tmp")
    temporary_markdown.write_text(markdown, encoding="utf-8")
    temporary_markdown.replace(markdown_path)
    if symmetry_frames:
        _atomic_csv(pd.concat(symmetry_frames, ignore_index=True), root / "symmetry_audit.csv")
    return summary
