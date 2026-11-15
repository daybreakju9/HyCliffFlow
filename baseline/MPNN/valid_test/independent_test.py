"""Run the existing matched baselines on two independent targets, without training."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
PROJECT_CANDIDATES = (HERE.parent, HERE.parent / "MPNN_FCNN")
PROJECT = next(
    (
        candidate for candidate in PROJECT_CANDIDATES
        if (candidate / "baseline" / "matched_training.py").is_file()
        and (candidate / "data").is_dir()
        and (candidate / "splits").is_dir()
        and (candidate / "results").is_dir()
    ),
    None,
)
if PROJECT is None:
    raise FileNotFoundError(
        "Cannot locate the MPNN_FCNN project. Expected baseline/matched_training.py, "
        "data/, splits/, and results/ either beside valid_test/ or in a sibling MPNN_FCNN/. "
        f"Checked: {', '.join(str(path) for path in PROJECT_CANDIDATES)}"
    )
sys.path.insert(0, str(PROJECT))

from baseline.config import load_family_config  # noqa: E402
from baseline.data import load_fixed_fold, load_target_data, normalized_sha256  # noqa: E402
from baseline.matched_training import (  # noqa: E402
    DISPLAY_NAMES,
    _build_model,
    _loader,
    _predict,
    matched_run_directory,
    resolve_device,
)
from baseline.metrics import METRIC_NAMES, evaluate_binary_classification  # noqa: E402


SOURCE = "thrombin"
TARGETS = ("mu_opioid_receptor", "melanocortin_receptor_4")
MODELS = ("fcnn_mmp", "fcnn_sub", "mpnn_mmp", "mpnn_sub")
FIGURE_METRICS = ("BA", "TPR", "TNR", "F1", "MCC", "AUC")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_path(result_dir: Path, model: str, seed: int, fold: int) -> Path:
    return matched_run_directory(result_dir, model, SOURCE, seed, fold) / "best_checkpoint.pt"


def load_checkpoint(path: Path):
    import torch

    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # PyTorch 1.8 does not have weights_only.
        return torch.load(path, map_location="cpu")


def checked_checkpoint(path: Path, model: str, seed: int, fold: int) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Missing frozen checkpoint: {path}")
    run_dir = path.parent
    config_path = run_dir / "config.yaml"
    metrics_path = run_dir / "metrics.json"
    metadata_path = run_dir / "run_metadata.json"
    for required in (config_path, metrics_path, metadata_path):
        if not required.is_file():
            raise FileNotFoundError(f"Missing training artifact: {required}")
    checkpoint = load_checkpoint(path)
    if not isinstance(checkpoint, dict) or not checkpoint.get("state_dict"):
        raise ValueError(f"{path}: expected a best_checkpoint.pt with state_dict")
    if not isinstance(checkpoint.get("validation_metrics"), dict):
        raise ValueError(f"{path}: missing Thrombin validation metrics")
    threshold = float(checkpoint.get("threshold", float("nan")))
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError(f"{path}: invalid validation threshold")
    selected = checkpoint["validation_metrics"]
    if not np.isclose(float(selected["threshold"]), threshold, atol=1e-8, rtol=0):
        raise ValueError(f"{path}: checkpoint threshold disagrees with validation metrics")
    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    identity = {"model": DISPLAY_NAMES[model], "target": SOURCE, "seed": seed, "fold": fold}
    for key, value in identity.items():
        if saved.get(key) != value or metadata.get(key) != value:
            raise ValueError(f"{path}: {key} disagrees with the requested source run")
    if saved.get("status") != "completed":
        raise ValueError(f"{path}: source run is not completed")
    for record in (saved, metadata):
        if not np.isclose(float(record["selected_threshold"]), threshold, atol=1e-8, rtol=0):
            raise ValueError(f"{path}: saved threshold differs from checkpoint")
        for name in ("BA", "MCC", "AUC"):
            if not np.isclose(float(record[f"best_val_{name}"]), float(selected[name]), atol=1e-6, rtol=0):
                raise ValueError(f"{path}: saved validation {name} differs from checkpoint")
    return {"path": path, "config_path": config_path, "checkpoint": checkpoint,
            "threshold": threshold, "saved": saved}


def source_audit(data_dir: Path, split_dir: Path, seed: int) -> dict:
    metadata_path = split_dir / f"seed_{seed}" / "split_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    records = {}
    for target in (SOURCE, *TARGETS):
        path = data_dir / f"{target}_mmps.csv"
        data = load_target_data(target, data_dir)
        expected = metadata["targets"][target]
        if len(data) != int(expected["source_rows"]):
            raise ValueError(f"{path}: row count differs from original split metadata")
        if normalized_sha256(path) != expected["source_sha256"]:
            raise ValueError(f"{path}: source CSV differs from original split metadata")
        records[target] = data
    return records


def pair_keys(data: pd.DataFrame) -> set:
    return {tuple(sorted((str(a), str(b)))) for a, b in
            zip(data["molregno1"], data["molregno2"])}


def molecule_keys(data: pd.DataFrame) -> set:
    return set(data["molregno1"].astype(str)) | set(data["molregno2"].astype(str))


def audit_rows(data: dict, data_dir: Path) -> list[dict]:
    source_pairs = pair_keys(data[SOURCE])
    source_molecules = molecule_keys(data[SOURCE])
    rows = []
    for target in TARGETS:
        frame = data[target]
        rows.append({
            "source": SOURCE, "target": target, "rows": len(frame),
            "positive": int(frame["label"].sum()),
            "negative": int((frame["label"] == 0).sum()),
            "source_csv_sha256": sha256(data_dir / f"{target}_mmps.csv"),
            "shared_pair_count": len(source_pairs & pair_keys(frame)),
            "shared_molecule_count": len(source_molecules & molecule_keys(frame)),
        })
    return rows


def predict(model, data: pd.DataFrame, model_name: str, config, device, seed: int):
    import torch

    loader = _loader(data, model_name, config, False, seed, 0)
    return _predict(model, loader, torch.nn.BCEWithLogitsLoss(), device)


def prediction_metrics(bundle, threshold: float) -> dict[str, float]:
    labels = (bundle.probabilities >= threshold).astype(int)
    return evaluate_binary_classification(bundle.labels, labels, bundle.probabilities)


def replay_validation(model, config, model_name: str, device, fold_data, seed: int,
                      checkpoint: dict, tolerance: float = 0.005) -> dict:
    bundle = predict(model, fold_data.validation, model_name, config, device, seed)
    if set(bundle.row_ids.tolist()) != set(fold_data.validation["row_id"].astype(int)):
        raise ValueError(f"{model_name} fold {fold_data.fold}: validation row IDs differ")
    current = prediction_metrics(bundle, checkpoint["threshold"])
    saved = checkpoint["checkpoint"]["validation_metrics"]
    differences = {name: abs(current[name] - float(saved[name])) for name in METRIC_NAMES}
    status = "exact" if all(value <= tolerance for value in differences.values()) else "mismatch"
    if status == "mismatch":
        # A validation threshold is itself one of the saved probabilities. Tiny
        # device differences can flip only samples exactly at that boundary.
        boundary = np.any(np.abs(bundle.probabilities - checkpoint["threshold"]) <= 1e-5)
        if boundary:
            alternatives = [prediction_metrics(bundle, checkpoint["threshold"] + delta)
                            for delta in (-1e-5, 1e-5)]
            if any(all(abs(candidate[name] - float(saved[name])) <= tolerance
                       for name in METRIC_NAMES) for candidate in alternatives):
                status = "threshold_boundary"
    if status == "mismatch":
        raise ValueError(f"{model_name} fold {fold_data.fold}: Thrombin validation replay "
                         f"does not match checkpoint: {differences}")
    return {"model": DISPLAY_NAMES[model_name], "seed": seed, "fold": fold_data.fold,
            "status": status, "threshold": checkpoint["threshold"],
            **{f"saved_{name}": float(saved[name]) for name in METRIC_NAMES},
            **{f"replay_{name}": current[name] for name in METRIC_NAMES}}


def prediction_frame(bundle, target: str, model_name: str, seed: int,
                     fold: int, threshold: float) -> pd.DataFrame:
    return pd.DataFrame({
        "model": DISPLAY_NAMES[model_name], "source": SOURCE, "target": target,
        "seed": seed, "fold": fold, "row_id": bundle.row_ids,
        "y_true": bundle.labels, "y_score": bundle.probabilities,
        "threshold": threshold,
        "y_pred": (bundle.probabilities >= threshold).astype(int),
    })


def summary_frame(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, target), group in metrics.groupby(["model", "target"], sort=False):
        if sorted(group["fold"].tolist()) != [1, 2, 3, 4, 5]:
            raise ValueError(f"{model}/{target}: expected five folds")
        row = {"model": model, "source": SOURCE, "target": target,
               "seed": int(group["seed"].iloc[0]), "fold_count": 5}
        for name in FIGURE_METRICS:
            row[f"{name}_mean"] = float(group[name].mean())
            row[f"{name}_std"] = float(group[name].std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


def make_figures(metrics: pd.DataFrame, output_dir: Path, seed: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for suffix, representation in (("mmp", "MMP"), ("sub", "SUB")):
        fig, axes = plt.subplots(2, 6, figsize=(18, 6), sharey="col")
        for row, target in enumerate(TARGETS):
            for col, name in enumerate(FIGURE_METRICS):
                ax = axes[row, col]
                samples = [metrics.loc[(metrics["model"] == DISPLAY_NAMES[model]) &
                                       (metrics["target"] == target), name].to_numpy()
                           for model in (f"fcnn_{suffix}", f"mpnn_{suffix}")]
                ax.boxplot(samples, labels=["FCNN", "MPNN"], showmeans=True)
                ax.set_ylim(-1.05 if name == "MCC" else -0.05, 1.05)
                if row == 0:
                    ax.set_title(name)
                if col == 0:
                    ax.set_ylabel("MOR" if row == 0 else "MC4R")
                ax.grid(axis="y", alpha=0.2)
        fig.suptitle(f"Frozen Thrombin seed {seed}, five folds - {representation}")
        fig.tight_layout()
        fig.savefig(output_dir / f"independent_test_{suffix}.png", dpi=180)
        fig.savefig(output_dir / f"independent_test_{suffix}.svg")
        plt.close(fig)


def evaluate(args) -> Path:
    import torch

    data_dir = Path(args.project_dir) / "data"
    split_dir = Path(args.project_dir) / "splits"
    result_dir = Path(args.project_dir) / "results"
    checkpoints = {(model, fold): checked_checkpoint(
        checkpoint_path(result_dir, model, args.seed, fold), model, args.seed, fold)
        for model in MODELS for fold in range(1, 6)}
    data = source_audit(data_dir, split_dir, args.seed)
    audit = audit_rows(data, data_dir)
    device = resolve_device(args.device)
    if args.preflight_only:
        print(f"Preflight passed: {len(checkpoints)} frozen Thrombin checkpoints; "
              f"targets: {', '.join(TARGETS)}")
        return Path(args.output_dir) / f"seed_{args.seed}"

    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    destination = output_root / f"seed_{args.seed}"
    with tempfile.TemporaryDirectory(prefix=f".seed_{args.seed}_", dir=output_root) as temporary:
        stage = Path(temporary)
        fold_rows, prediction_frames, replay_rows, manifest = [], [], [], []
        for model_name in MODELS:
            for fold in range(1, 6):
                record = checkpoints[(model_name, fold)]
                config = load_family_config(record["config_path"])
                net = _build_model(model_name, config, device.type == "cuda").to(device)
                net.load_state_dict(record["checkpoint"]["state_dict"], strict=True)
                net.eval()
                frozen_fold = load_fixed_fold(SOURCE, args.seed, fold, data_dir, split_dir)
                replay_rows.append(replay_validation(
                    net, config, model_name, device, frozen_fold, args.seed, record))
                manifest.append({"model": DISPLAY_NAMES[model_name], "source": SOURCE,
                                 "seed": args.seed, "fold": fold,
                                 "checkpoint": str(record["path"].relative_to(args.project_dir)),
                                 "checkpoint_sha256": sha256(record["path"]),
                                 "threshold": record["threshold"],
                                 "threshold_source": "Thrombin validation"})
                for target in TARGETS:
                    bundle = predict(net, data[target], model_name, config, device, args.seed)
                    if set(bundle.row_ids.tolist()) != set(data[target]["row_id"].astype(int)):
                        raise ValueError(f"{model_name}/{target}/fold_{fold}: predicted rows differ")
                    score = prediction_metrics(bundle, record["threshold"])
                    fold_rows.append({"model": DISPLAY_NAMES[model_name], "source": SOURCE,
                                      "target": target, "seed": args.seed, "fold": fold,
                                      "n_samples": len(bundle.row_ids),
                                      "threshold": record["threshold"],
                                      **{name: score[name] for name in FIGURE_METRICS}})
                    prediction_frames.append(prediction_frame(
                        bundle, target, model_name, args.seed, fold, record["threshold"]))
                    print(f"{DISPLAY_NAMES[model_name]} fold {fold} -> {target}: "
                          f"BA={score['BA']:.4f} AUC={score['AUC']:.4f}", flush=True)
                del net
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        fold_metrics = pd.DataFrame(fold_rows)
        fold_metrics.to_csv(stage / "fold_metrics.csv", index=False)
        summary_frame(fold_metrics).to_csv(stage / "summary_metrics.csv", index=False)
        pd.concat(prediction_frames, ignore_index=True).to_csv(stage / "predictions.csv", index=False)
        pd.DataFrame(replay_rows).to_csv(stage / "validation_replay.csv", index=False)
        pd.DataFrame(audit).to_csv(stage / "dataset_audit.csv", index=False)
        (stage / "run_manifest.json").write_text(json.dumps({
            "source": SOURCE, "targets": list(TARGETS), "seed": args.seed,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "checkpoints": manifest, "dataset_audit": audit,
            "metric_policy": "baseline.metrics.evaluate_binary_classification; fixed source validation threshold",
        }, indent=2), encoding="utf-8")
        if not args.no_plot:
            make_figures(fold_metrics, stage, args.seed)
        if destination.exists():
            backup = output_root / (destination.name + ".previous_" +
                                    datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
            if backup.exists():
                raise FileExistsError(backup)
            destination.rename(backup)
        shutil.move(str(stage), str(destination))
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42, choices=(42, 0, 2026))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", type=Path, default=HERE / "output")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    args.project_dir = PROJECT.resolve()
    args.output_dir = args.output_dir.resolve()
    print(f"Output: {evaluate(args)}")


if __name__ == "__main__":
    main()
