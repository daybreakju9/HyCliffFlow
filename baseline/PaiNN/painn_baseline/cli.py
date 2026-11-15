"""Command-line orchestration for preflight, smoke, single, and 45-run jobs."""

import argparse
import copy
import importlib.util
import json
import os
import sys
from functools import partial
from pathlib import Path

import numpy as np

from painn_baseline.config import (
    DEFAULT_CONFIG_PATH,
    PAIR_FUSIONS,
    VALID_DATASETS,
    VALID_FOLDS,
    VALID_SEEDS,
    conformer_cache_path,
    load_config,
    model_variant,
    stable_hash,
    validate_run_identity,
)
from painn_baseline.data import (
    ConformerIndex,
    PairDataset,
    SubPairDataset,
    collate_pairs,
    file_sha256,
    load_source_rows,
    load_split_manifest,
    split_hash,
    split_row_ids,
    validate_manifest,
)
from painn_baseline.metrics import class_weights
from painn_baseline.reporting import (
    RunLogger,
    runtime_environment,
    write_failure,
    write_json_atomic,
    write_run_status,
    write_summary,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PROJECT_ROOT.parents[1]
UPSTREAM_COMMIT = "068cea8e561b72b9d97cfa39289cd9dcb8bcb1df"


def build_parser():
    parser = argparse.ArgumentParser(description="Official-source PaiNN Activity Cliff baseline")
    parser.add_argument("--dataset", choices=VALID_DATASETS)
    parser.add_argument("--seed", type=int, choices=VALID_SEEDS)
    parser.add_argument("--fold", type=int, choices=VALID_FOLDS)
    parser.add_argument("--model", type=str.lower, choices=tuple(PAIR_FUSIONS),
                        help="MMP (default) or SUB")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--output-dir")
    parser.add_argument("--resume", nargs="?", const="auto")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--all", dest="run_all", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    return parser


def smoke_subset(source_rows, row_ids, limit):
    row_ids = [int(row_id) for row_id in row_ids]
    if len(row_ids) <= int(limit):
        return row_ids
    by_class = {
        0: [row_id for row_id in row_ids if int(source_rows[row_id]["label"]) == 0],
        1: [row_id for row_id in row_ids if int(source_rows[row_id]["label"]) == 1],
    }
    if not by_class[0] or not by_class[1]:
        raise ValueError("smoke subset requires both classes")
    positive_count = min(len(by_class[1]), max(1, int(limit) // 4))
    negative_count = min(len(by_class[0]), int(limit) - positive_count)
    selected = set(by_class[1][:positive_count] + by_class[0][:negative_count])
    return [row_id for row_id in row_ids if row_id in selected]


def _project_path(value):
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _data_path(config, key, default, checkout_path):
    value = config["data"][key]
    path = _project_path(value)
    return REPOSITORY_ROOT / checkout_path if value == default and not path.exists() else path


def _conformer_path(config):
    path = conformer_cache_path(config, PROJECT_ROOT)
    if not path.exists() and PROJECT_ROOT in path.parents:
        return REPOSITORY_ROOT / path.relative_to(PROJECT_ROOT)
    return path


def apply_cli_overrides(config, arguments):
    effective = copy.deepcopy(config)
    selected = getattr(arguments, "model", None)
    if selected is not None and selected != model_variant(effective):
        effective["model"]["variant"] = selected
        effective["model"]["pair_fusion"] = PAIR_FUSIONS[selected]
        effective["output"]["root"] = "results/PaiNN_SUB" if selected == "sub" else "results/PaiNN"
    if arguments.batch_size is not None:
        if arguments.batch_size <= 0:
            raise ValueError("batch size must be positive")
        effective["training"]["batch_size"] = int(arguments.batch_size)
    if arguments.num_workers is not None:
        if arguments.num_workers < 0:
            raise ValueError("num workers must be non-negative")
        effective["data"]["num_workers"] = int(arguments.num_workers)
    if arguments.output_dir:
        effective["output"]["root"] = arguments.output_dir
    if arguments.smoke_test:
        effective["training"]["max_epochs"] = 1
    return effective


def run_preflight(config):
    report = {
        "status": "ok",
        "upstream_commit": UPSTREAM_COMMIT,
        "config_hash": stable_hash(config),
        "datasets": {},
        "warnings": [],
        "errors": [],
        "dependency_discovery": {
            "python": sys.version,
            "torch_module_found": importlib.util.find_spec("torch") is not None,
            "rdkit_module_found": importlib.util.find_spec("rdkit") is not None,
            "sklearn_module_found": importlib.util.find_spec("sklearn") is not None,
        },
    }
    for dependency in ("torch", "rdkit", "sklearn"):
        key = "{}_module_found".format(dependency)
        if not report["dependency_discovery"][key]:
            report["errors"].append(
                "required module {!r} was not found; activate requirements.yml on the server".format(
                    dependency
                )
            )
    is_sub = model_variant(config) == "sub"
    columns = ("substituent1", "substituent2") if is_sub else ("smiles1", "smiles2")
    data_root = _data_path(config, "data_dir", "data", "data")
    splits = _data_path(config, "split_dir", "splits", "baseline/retrain_inputs/splits")
    cache_directory = _conformer_path(config)
    conformers = ConformerIndex.from_directory(cache_directory)
    has_conformer = conformers.has_conformer if is_sub else conformers.contains_exact
    report["conformer_records"] = len(conformers)
    for dataset in config["experiment"]["datasets"]:
        source_path = data_root / "{}_mmps.csv".format(dataset)
        source = load_source_rows(source_path, require_sub=is_sub)
        current_hash = file_sha256(source_path)
        dataset_report = {
            "source_rows": len(source),
            "source_sha256": current_hash,
            "seeds": {},
        }
        missing = sorted({
            row[key]
            for row in source
            for key in columns
            if not has_conformer(row[key])
        })
        report_key = "missing_conformers" if is_sub else "missing_exact_conformers"
        dataset_report[report_key] = len(missing)
        if missing:
            report["errors"].append(
                "{} has {} SMILES without a usable conformer cache match".format(dataset, len(missing))
            )
        for seed in config["experiment"]["seeds"]:
            split_root = splits / "seed_{}".format(seed)
            metadata_path = split_root / "split_metadata.json"
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            recorded_hash = metadata["targets"][dataset]["source_sha256"].lower()
            if recorded_hash != current_hash.lower():
                report["warnings"].append(
                    "{} seed {} split metadata source_sha256 is stale: recorded={} current={}".format(
                        dataset, seed, recorded_hash, current_hash.lower()
                    )
                )
            manifest = load_split_manifest(
                split_root / "{}_fivefold_splits.csv".format(dataset)
            )
            validation = validate_manifest(source, manifest, dataset, seed)
            dataset_report["seeds"][str(seed)] = validation
        report["datasets"][dataset] = dataset_report
    if report["errors"]:
        report["status"] = "failed"
    return report


def _worker_seed(worker_id):
    import random
    import torch

    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def _build_loaders(config, dataset, seed, fold, smoke_test):
    import torch
    from torch.utils.data import DataLoader

    data_root = _data_path(config, "data_dir", "data", "data")
    split_root = _data_path(config, "split_dir", "splits", "baseline/retrain_inputs/splits") / "seed_{}".format(seed)
    is_sub = model_variant(config) == "sub"
    source = load_source_rows(data_root / "{}_mmps.csv".format(dataset), require_sub=is_sub)
    manifest = load_split_manifest(split_root / "{}_fivefold_splits.csv".format(dataset))
    validation = validate_manifest(source, manifest, dataset, seed)
    row_ids = {
        name: split_row_ids(manifest, fold, name)
        for name in ("train", "validation", "test")
    }
    if smoke_test:
        limits = {"train": 256, "validation": 128, "test": 128}
        row_ids = {
            name: smoke_subset(source, values, limits[name])
            for name, values in row_ids.items()
        }
    conformers = ConformerIndex.from_directory(_conformer_path(config))
    dataset_class = SubPairDataset if is_sub else PairDataset
    datasets = {
        name: dataset_class(source, values, dataset, conformers)
        for name, values in row_ids.items()
    }
    collate = partial(collate_pairs, cutoff=float(config["model"]["cutoff"]))
    loaders = {}
    for offset, name in enumerate(("train", "validation", "test"), start=1):
        generator = torch.Generator()
        generator.manual_seed(int(seed) + int(fold) * 1000 + offset)
        loaders[name] = DataLoader(
            datasets[name],
            batch_size=int(config["training"]["batch_size"]),
            shuffle=name == "train",
            num_workers=int(config["data"]["num_workers"]),
            collate_fn=collate,
            worker_init_fn=_worker_seed,
            generator=generator,
            drop_last=False,
        )
    hashes = {name: split_hash(values) for name, values in row_ids.items()}
    sizes = {name: len(values) for name, values in row_ids.items()}
    weights = class_weights([source[row_id]["label"] for row_id in row_ids["train"]])
    return loaders, hashes, sizes, weights, validation


def run_single(config, dataset, seed, fold, device, amp=False, resume=None, smoke_test=False):
    dataset, seed, fold = validate_run_identity(dataset, seed, fold)
    root = _project_path(config["output"]["root"])
    if smoke_test:
        root = root / "SMOKE_TEST_NOT_FOR_PAPER"
    output = root / dataset / "seed_{}".format(seed) / "fold_{}".format(fold)
    output.mkdir(parents=True, exist_ok=True)
    identity = {"dataset": dataset, "seed": seed, "fold": fold, "smoke_test": bool(smoke_test)}
    logger = RunLogger(output / "train.log")
    try:
        import torch
        from painn_baseline.model import build_model, trainable_parameter_count
        from painn_baseline.training import run_config_hash, train_one_fold

        write_json_atomic(output / "config.json", {
            "run_identity": identity,
            "config": config,
            "config_hash": run_config_hash(config, identity),
        })
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested but torch.cuda.is_available() is false")
        loaders, hashes, sizes, weights, _ = _build_loaders(config, dataset, seed, fold, smoke_test)
        model = build_model(config)
        environment = runtime_environment()
        logger("environment={}".format(json.dumps(environment, sort_keys=True)))
        logger(
            "start dataset={} seed={} fold={} smoke={} device={} parameters={} "
            "sizes={} class_weights={} upstream_commit={}".format(
                dataset, seed, fold, smoke_test, device,
                trainable_parameter_count(model), sizes, weights, UPSTREAM_COMMIT,
            )
        )
        resume_path = None
        if resume:
            resume_path = output / "best_checkpoint.pt" if resume == "auto" else Path(resume)
            if not resume_path.exists():
                raise FileNotFoundError("resume checkpoint does not exist: {}".format(resume_path))
        metrics = train_one_fold(
            config=config,
            run_identity=identity,
            split_hashes=hashes,
            upstream_commit=UPSTREAM_COMMIT,
            model=model,
            train_loader=loaders["train"],
            validation_loader=loaders["validation"],
            test_loader=loaders["test"],
            training_class_weights=weights,
            output_directory=output,
            device=device,
            resume_path=resume_path,
            amp=amp,
            log=logger,
            split_sizes=sizes,
        )
        logger("complete metrics={}".format(json.dumps(metrics, sort_keys=True)))
        return metrics
    except Exception as exc:
        logger("failed {}: {}".format(type(exc).__name__, exc))
        last_epoch = None
        runtime_state = output / "runtime_state.json"
        if runtime_state.exists():
            try:
                last_epoch = json.loads(runtime_state.read_text(encoding="utf-8")).get("last_epoch")
            except (OSError, ValueError, json.JSONDecodeError):
                last_epoch = None
        write_failure(
            output / "failure.json", exc, identity, config=config,
            epoch=last_epoch,
            environment=runtime_environment(),
        )
        raise


def run_all(config, device, amp=False, resume=None, smoke_test=False):
    root = _project_path(config["output"]["root"])
    if smoke_test:
        root = root / "SMOKE_TEST_NOT_FOR_PAPER"
    for dataset in config["experiment"]["datasets"]:
        for seed in config["experiment"]["seeds"]:
            for fold in config["experiment"]["folds"]:
                try:
                    run_single(config, dataset, seed, fold, device, amp, resume, smoke_test)
                except Exception:
                    continue
    status = write_run_status(root, config)
    write_summary(root, config, UPSTREAM_COMMIT)
    return status


def main(argv=None):
    arguments = build_parser().parse_args(argv)
    config = apply_cli_overrides(load_config(arguments.config), arguments)
    if arguments.preflight:
        report = run_preflight(config)
        output = _project_path(config["output"]["root"]) / "PAINN_PREFLIGHT.json"
        write_json_atomic(output, report)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["status"] == "ok" else 2
    if arguments.run_all:
        status = run_all(config, arguments.device, arguments.amp, arguments.resume, arguments.smoke_test)
        return 0 if status["all_complete"] else 1
    if arguments.dataset is None or arguments.seed is None or arguments.fold is None:
        raise SystemExit("single-run mode requires --dataset, --seed, and --fold")
    run_single(
        config, arguments.dataset, arguments.seed, arguments.fold,
        arguments.device, arguments.amp, arguments.resume, arguments.smoke_test,
    )
    return 0

