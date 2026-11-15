from __future__ import annotations

import argparse
from pathlib import Path
import sys

from baseline.audit import write_matched_audits, write_split_audits
from baseline.matched_training import MATCHED_MODELS, run_matched_baseline
from baseline.models import RepresentationUnavailableError, require_available_model
from baseline.results import summarize_matched_results, summarize_results


TARGETS = ("thrombin", "mu_opioid_receptor", "melanocortin_receptor_4")
SEEDS = (42, 0, 2026)
TARGET_ALIASES = {
    "thrombin": "thrombin",
    "mor": "mu_opioid_receptor",
    "mu_opioid_receptor": "mu_opioid_receptor",
    "mc4r": "melanocortin_receptor_4",
    "melanocortin_receptor_4": "melanocortin_receptor_4",
}


def normalize_target(value: str) -> str:
    normalized = value.strip().lower().replace("-", "_")
    if normalized == "all":
        return "all"
    if normalized not in TARGET_ALIASES:
        raise ValueError(f"unknown target {value!r}; choose Thrombin, MOR, MC4R, or all")
    return TARGET_ALIASES[normalized]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fixed-split Activity Cliff baselines")
    parser.add_argument("--target", default="all")
    parser.add_argument("--model", default="all")
    parser.add_argument("--seed", "--random_seed", dest="seed", type=int, default=42)
    parser.add_argument("--fold", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--data-dir", "--data_dir", dest="data_dir", type=Path, default=Path("./data"))
    parser.add_argument("--split-dir", "--split_dir", dest="split_dir", type=Path, default=Path("./splits"))
    parser.add_argument("--result-dir", "--result_dir", dest="result_dir", type=Path, default=Path("./results"))
    parser.add_argument("--config-dir", "--config_dir", dest="config_dir", type=Path, default=Path("./configs"))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--num-workers", "--num_workers", dest="num_workers", type=int, default=0)
    parser.add_argument("--n-trials", "--n_trials", dest="n_trials", type=int, default=100)
    parser.add_argument("--search-epochs", "--search_epochs", dest="search_epochs", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int, default=128)
    return parser


def _targets(value: str) -> list[str]:
    normalized = normalize_target(value)
    return list(TARGETS) if normalized == "all" else [normalized]


def _models(value: str) -> list[str]:
    if value.strip().lower() == "all":
        return list(MATCHED_MODELS)
    return [require_available_model(value)]


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.seed not in SEEDS:
        raise ValueError(f"seed must be one of {SEEDS}")
    targets = _targets(args.target)
    try:
        models = _models(args.model)
    except RepresentationUnavailableError as error:
        print(str(error), file=sys.stderr)
        raise
    matched = [model for model in models if model in MATCHED_MODELS]
    if matched:
        write_matched_audits(args.data_dir, args.split_dir, args.result_dir, targets, list(SEEDS))
        for target in targets:
            for model in matched:
                run_matched_baseline(
                    model, target, args.seed, args.fold, args.data_dir, args.split_dir,
                    args.result_dir, args.config_dir, args.device, args.force,
                    args.num_workers, args.epochs,
                )
        summarize_matched_results(args.result_dir)
    if "mpnn_sep" in models:
        from baseline.training import TrainingSettings, run_mpnn_sep

        write_split_audits(
            args.data_dir, args.split_dir, args.result_dir, targets, list(SEEDS), validate_structures=True
        )
        settings = TrainingSettings(
            device=args.device, batch_size=args.batch_size, num_workers=args.num_workers,
            n_trials=args.n_trials, search_epochs=args.search_epochs, epochs=args.epochs,
        )
        for target in targets:
            run_mpnn_sep(target, args.seed, args.fold, args.data_dir, args.split_dir, args.result_dir, settings)
        summarize_results(args.result_dir)
    return 0


if __name__ == "__main__":
    try:
        code = main()
    except RepresentationUnavailableError:
        code = 2
    raise SystemExit(code)
