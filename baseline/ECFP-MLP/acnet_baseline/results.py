from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Iterable

import pandas as pd

from .training import FoldTrainingResult


METRIC_NAMES = (
    "BA",
    "Accuracy",
    "Precision",
    "Recall",
    "Specificity",
    "F1",
    "MCC",
    "ROC-AUC",
)


def _atomic_csv(frame: pd.DataFrame, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        frame.to_csv(temporary, index=False)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def _atomic_json(content: dict, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        temporary.write_text(
            json.dumps(content, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


@contextmanager
def _exclusive_file_lock(
    path: Path,
    timeout_seconds: float = 60.0,
    poll_seconds: float = 0.05,
):
    """Serialize aggregate result updates across processes without dependencies."""

    path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout_seconds
    descriptor = None
    while descriptor is None:
        try:
            descriptor = os.open(
                path,
                os.O_CREAT | os.O_EXCL | os.O_WRONLY,
            )
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"timed out waiting for result lock: {path}")
            time.sleep(poll_seconds)
    try:
        os.write(descriptor, str(os.getpid()).encode("ascii"))
        yield
    finally:
        os.close(descriptor)
        path.unlink(missing_ok=True)


class ResultWriter:
    def __init__(self, root: str | Path):
        self.root = Path(root)

    def _run_dir(self, result: FoldTrainingResult) -> Path:
        return self.root / result.target / f"{result.model}_{result.setting}"

    def write_fold(
        self,
        result: FoldTrainingResult,
        test_frame: pd.DataFrame,
        warnings: Iterable[str] = (),
    ) -> dict[str, Path]:
        with _exclusive_file_lock(self.root / ".results.lock"):
            return self._write_fold_locked(result, test_frame, warnings)

    def _write_fold_locked(
        self,
        result: FoldTrainingResult,
        test_frame: pd.DataFrame,
        warnings: Iterable[str] = (),
    ) -> dict[str, Path]:
        run_dir = self._run_dir(result)
        stem = f"seed_{result.seed}_fold_{result.fold}"
        metrics_row = {
            "target": result.target,
            "setting": result.setting,
            "model": result.model,
            "seed": result.seed,
            "fold": result.fold,
            "num_test": len(result.test_labels),
            "best_epoch": result.best_epoch,
            "threshold": result.threshold,
            **result.metrics,
        }

        indexed = test_frame.set_index("sample_id", drop=False)
        missing = set(result.test_sample_ids).difference(indexed.index)
        if missing:
            raise ValueError(f"test result references unknown sample IDs: {sorted(missing)}")
        ordered = indexed.loc[result.test_sample_ids]
        source_labels = ordered["label"].astype(int).tolist()
        if source_labels != result.test_labels:
            raise ValueError("test result labels do not match the fixed split")
        predictions = pd.DataFrame(
            {
                "sample_id": result.test_sample_ids,
                "molregno1": ordered["molregno1"].tolist(),
                "molregno2": ordered["molregno2"].tolist(),
                "label": result.test_labels,
                "probability": result.test_probabilities,
            "prediction": result.test_predictions,
            }
        )
        metrics_destination = run_dir / f"{stem}.csv"
        predictions_destination = run_dir / f"{stem}_predictions.csv"
        config_destination = run_dir / f"{stem}_config.json"
        config_content = {
            "target": result.target,
            "setting": result.setting,
            "model": result.model,
            "seed": result.seed,
            "fold": result.fold,
            "best_epoch": result.best_epoch,
            "threshold": result.threshold,
            "validation_evaluations": result.validation_evaluations,
            "test_evaluations": result.test_evaluations,
            "max_sequence_length": result.max_sequence_length,
            "max_sequence_length_source": result.max_sequence_length_source,
            "warnings": list(warnings),
            "training": result.config,
            "status": "writing",
        }
        # Any fold replacement makes the aggregate stale immediately.  A new
        # summary is published only after all completed fold triplets validate.
        (self.root / "results_summary.csv").unlink(missing_ok=True)
        # Invalidate any previous completion marker before replacing payloads.
        config_path = _atomic_json(
            config_content, config_destination
        )
        predictions_path = _atomic_csv(
            predictions, predictions_destination
        )
        metrics_path = _atomic_csv(
            pd.DataFrame([metrics_row]), metrics_destination
        )
        # The complete config is the final atomic completion marker.
        config_content["status"] = "complete"
        config_path = _atomic_json(config_content, config_destination)
        return {
            "metrics": metrics_path,
            "predictions": predictions_path,
            "config": config_path,
        }

    def write_split_audit(self, rows: Iterable[dict]) -> Path:
        with _exclusive_file_lock(self.root / ".results.lock"):
            return self._write_split_audit_locked(rows)

    def _write_split_audit_locked(self, rows: Iterable[dict]) -> Path:
        destination = self.root / "split_check.csv"
        new_rows = pd.DataFrame(list(rows))
        if new_rows.empty:
            raise ValueError("split audit requires at least one row")
        if destination.exists():
            previous = pd.read_csv(destination)
            combined = pd.concat([previous, new_rows], ignore_index=True)
        else:
            combined = new_rows
        keys = ["target", "seed", "fold", "split"]
        combined = combined.drop_duplicates(keys, keep="last").sort_values(keys)
        return _atomic_csv(combined.reset_index(drop=True), destination)

    def write_summary(self) -> Path:
        with _exclusive_file_lock(self.root / ".results.lock"):
            return self._write_summary_locked()

    def _write_summary_locked(self) -> Path:
        frames = []
        for path in self.root.rglob("seed_*_fold_*.csv"):
            if path.name.endswith("_predictions.csv"):
                continue
            stem = path.stem
            predictions_path = path.with_name(f"{stem}_predictions.csv")
            config_path = path.with_name(f"{stem}_config.json")
            if not predictions_path.exists() or not config_path.exists():
                continue
            try:
                config = json.loads(config_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if config.get("status") != "complete":
                continue
            frame = pd.read_csv(path)
            if set(METRIC_NAMES).issubset(frame.columns):
                if len(frame) != 1:
                    continue
                row = frame.iloc[0]
                identity = {
                    "target": str(row["target"]),
                    "model": str(row["model"]),
                    "setting": str(row["setting"]),
                    "seed": int(row["seed"]),
                    "fold": int(row["fold"]),
                }
                if any(config.get(key) != value for key, value in identity.items()):
                    continue
                predictions = pd.read_csv(predictions_path)
                if len(predictions) != int(row["num_test"]):
                    continue
                frames.append(frame)
        if not frames:
            raise ValueError(f"no fold metric files found under {self.root}")
        all_metrics = pd.concat(frames, ignore_index=True)
        group_columns = ["target", "model", "setting"]
        summary_rows = []
        for keys, group in all_metrics.groupby(group_columns, sort=True):
            row = dict(zip(group_columns, keys))
            row["runs"] = len(group)
            for metric in METRIC_NAMES:
                row[f"{metric}_mean"] = float(group[metric].mean())
                row[f"{metric}_std"] = float(group[metric].std(ddof=1))
            summary_rows.append(row)
        return _atomic_csv(
            pd.DataFrame(summary_rows), self.root / "results_summary.csv"
        )

