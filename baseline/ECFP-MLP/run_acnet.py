#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path
import sys

from acnet_baseline.config import OFFICIAL_SEEDS, TARGETS, normalize_target
from acnet_baseline.data import SplitAuditError, load_fold, validate_setting
from acnet_baseline.results import ResultWriter
from acnet_baseline.training import TrainingConfig, train_fold

import torch


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run ACNet ECFP-MLP/GRU/LSTM MMP adapters or experimental SUB extensions "
            "on fixed splits."
        )
    )
    parser.add_argument("--target", default="all")
    parser.add_argument("--model", choices=("ecfp_mlp", "gru", "lstm"), default="ecfp_mlp")
    parser.add_argument("--setting", choices=("mmp", "sub"), default="mmp")
    parser.add_argument(
        "--random_seed", "--random-seed", type=int, choices=OFFICIAL_SEEDS, required=True
    )
    parser.add_argument("--fold", type=int, choices=range(1, 6))
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--data_dir", "--data-dir", default="./data")
    parser.add_argument("--split_dir", "--split-dir", default="./splits")
    parser.add_argument("--result_dir", "--result-dir", default="./results")
    parser.add_argument("--max_epochs", "--max-epochs", type=int, default=300)
    parser.add_argument("--batch_size", "--batch-size", type=int, default=256)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--num_workers", "--num-workers", type=int, default=0)
    parser.add_argument(
        "--audit_only",
        "--audit-only",
        action="store_true",
        help="Validate fixed splits and write split_check.csv without training.",
    )
    return parser


def _targets(value: str, parser: argparse.ArgumentParser) -> list[str]:
    if value.strip().lower() == "all":
        return list(TARGETS)
    try:
        return [normalize_target(value)]
    except ValueError as exc:
        parser.error(str(exc))


def _save_best_checkpoint(path: Path, result, state: dict) -> None:
    """Atomically save the validation-selected state and inference metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(descriptor)
    try:
        torch.save({
            "model_state_dict": state,
            "target": result.target,
            "model": result.model,
            "setting": result.setting,
            "seed": result.seed,
            "fold": result.fold,
            "best_epoch": result.best_epoch,
            "threshold": result.threshold,
        }, temporary_name)
        os.replace(temporary_name, path)
    finally:
        Path(temporary_name).unlink(missing_ok=True)


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        setting = validate_setting(args.setting)
    except ValueError as exc:
        parser.error(str(exc))
    targets = _targets(args.target, parser)
    folds = [args.fold] if args.fold is not None else list(range(1, 6))
    writer = ResultWriter(args.result_dir)
    audit_rows = []
    completed_runs = 0

    for target in targets:
        for fold in folds:
            bundle = load_fold(
                Path(args.data_dir),
                Path(args.split_dir),
                target,
                args.random_seed,
                fold,
                setting=setting,
                model_name=args.model,
            )
            audit_rows.extend(bundle.audit_rows)
            fold_audit_passed = all(
                row.get("status") == "passed" for row in bundle.audit_rows
            )
            audit_status = "passed" if fold_audit_passed else "failed"
            print(
                f"[AUDIT] target={target} seed={args.random_seed} fold={fold} "
                f"train={len(bundle.train)} validation={len(bundle.validation)} "
                f"test={len(bundle.test)} status={audit_status}",
                flush=True,
            )
            for warning in bundle.warnings:
                print(f"[AUDIT WARNING] {warning}", file=sys.stderr, flush=True)
            if not fold_audit_passed:
                audit_path = writer.write_split_audit(audit_rows)
                print(f"[AUDIT] report={audit_path}", flush=True)
                raise SplitAuditError(
                    f"fixed-split coverage audit failed for target={target}, "
                    f"seed={args.random_seed}, fold={fold}"
                )
            if args.audit_only:
                continue

            print(
                f"[TRAIN] target={target} model={args.model} setting={setting} "
                f"seed={args.random_seed} fold={fold} device={args.device}",
                flush=True,
            )
            captured = {}

            def capture_best(model):
                captured["state"] = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }

            result = train_fold(
                TrainingConfig(
                    model_name=args.model,
                    device=args.device,
                    seed=args.random_seed,
                    setting=setting,
                    max_epochs=args.max_epochs,
                    batch_size=args.batch_size,
                    patience=args.patience,
                    num_workers=args.num_workers,
                ),
                bundle,
                checkpoint_callback=capture_best,
            )
            if not captured:
                raise RuntimeError("Best model state was not captured")
            paths = writer.write_fold(result, bundle.test, bundle.warnings)
            checkpoint_path = paths["config"].with_name(
                f"seed_{result.seed}_fold_{result.fold}_best.pt"
            )
            _save_best_checkpoint(checkpoint_path, result, captured.pop("state"))
            completed_runs += 1
            print(
                f"[RESULT] target={target} fold={fold} BA={result.metrics['BA']:.6f} "
                f"ROC-AUC={result.metrics['ROC-AUC']:.6f} metrics={paths['metrics']} "
                f"checkpoint={checkpoint_path}",
                flush=True,
            )

    audit_path = writer.write_split_audit(audit_rows)
    print(f"[AUDIT] report={audit_path}", flush=True)
    if completed_runs:
        summary_path = writer.write_summary()
        print(f"[SUMMARY] runs={completed_runs} path={summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
