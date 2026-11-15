"""Five-fold training and checkpoint prediction entry point."""
import json
import logging
import platform
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from args import DATASETS, build_parser
from data_preprocessing import canonicalize_smiles, smiles_to_graph
from dataset import load_pair_frame, load_shared_folds, make_loader
from utils.metrics import compute_binary_metrics, summarize_fold_metrics
from utils.seed import set_seed
from utils.train import load_checkpoint, predict_loader, train_fold

def resolve_device(requested):
    if requested == "auto": return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA was requested ({requested}) but is not available")
    return torch.device(requested)

def configure_logging(run_dir=None):
    handlers = [logging.StreamHandler()]
    if run_dir:
        Path(run_dir).mkdir(parents=True, exist_ok=True); handlers.append(logging.FileHandler(Path(run_dir) / "run.log", encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", handlers=handlers, force=True)

def validate_frame_graphs(frame, dataset_name, model_type):
    columns = ["smiles1", "smiles2"] if model_type == "mmp" else ["core", "substituent1", "substituent2"]
    unique = pd.unique(pd.concat([frame[column] for column in columns], ignore_index=True))
    for position, smiles in enumerate(unique):
        try: smiles_to_graph(smiles)
        except ValueError as exc: raise ValueError(f"{dataset_name}: invalid molecule {position}: {smiles!r}") from exc
    return len(unique)

def _write_json(path, value): Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

def run_dataset(name, args):
    data_path = Path(args.data_dir) / DATASETS[name]; frame = load_pair_frame(data_path, model_type=args.model)
    folds, manifest, split_metadata, manifest_path, metadata_path = load_shared_folds(
        frame, name, args.seed, split_dir=args.split_dir, source_path=data_path
    )
    graph_count = validate_frame_graphs(frame, name, args.model)
    logging.info("%s: samples=%d positives=%d negatives=%d unique_molecules=%d shared_manifest=%s",
                 name, len(frame), int(frame.label.sum()), int((1-frame.label).sum()), graph_count, manifest_path)
    for number, fold in enumerate(folds, 1):
        logging.info("%s seed=%d fold=%d train=%d validation=%d test=%d", name, args.seed, number,
                     len(fold.train_indices), len(fold.validation_indices), len(fold.test_indices))
    if args.validate_only: return
    run_dir = Path(args.output_dir) / args.model.upper() / name / f"seed_{args.seed}"
    if run_dir.exists() and any(run_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"result directory already exists: {run_dir}; pass --overwrite to reuse it")
    run_dir.mkdir(parents=True, exist_ok=True); configure_logging(run_dir)
    config_dict = vars(args).copy(); config_dict.update({"dataset_name": name, "data_path": str(data_path), "device": str(args.device)})
    _write_json(run_dir / "config.json", config_dict)
    manifest.to_csv(run_dir / "splits.csv", index=False)
    _write_json(run_dir / "split_metadata.json", split_metadata)
    selected = [args.fold] if args.fold else list(range(1, 6)); results = []
    config = SimpleNamespace(**vars(args)); config.run_dir = run_dir
    for number in selected:
        logging.info("training %s fold %d", name, number); results.append(train_fold(frame, folds[number-1], number, config))
    metrics_frame = pd.DataFrame(results); metrics_frame.to_csv(run_dir / "fold_metrics.csv", index=False)
    if not args.fold: summarize_fold_metrics(metrics_frame).to_csv(run_dir / "summary.csv", index=False)

def run_train(args):
    args.device = resolve_device(args.device); args.deterministic = not args.non_deterministic
    set_seed(args.seed, args.deterministic); configure_logging()
    names = list(DATASETS) if args.dataset == "all" else [args.dataset]
    for name in names: run_dataset(name, args)

def run_predict(args):
    device = resolve_device(args.device)
    model, payload = load_checkpoint(args.checkpoint, device); model.to(device)
    model_type = payload.get("model_config", {}).get("model_type", "mmp")
    frame = load_pair_frame(args.input_csv, require_label=False, model_type=model_type)
    validate_frame_graphs(frame, Path(args.input_csv).name, model_type)
    loader = make_loader(frame, args.batch_size, num_workers=args.num_workers, require_label="label" in frame, model_type=model_type)
    rows, labels, probs = predict_loader(model, loader, device)
    output = pd.DataFrame({"row_index": rows, "probability": probs, "prediction": (probs >= 0.5).astype(int)})
    if "label" in frame:
        output["label"] = labels.astype(int); _write_json(Path(args.output_csv).with_suffix(".metrics.json"), compute_binary_metrics(labels, probs))
    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True); output.to_csv(args.output_csv, index=False)

def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "train": run_train(args)
    else: run_predict(args)

if __name__ == "__main__": main()
