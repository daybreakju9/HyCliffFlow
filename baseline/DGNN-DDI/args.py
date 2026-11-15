"""Command-line interface for the DGNN-DDI activity-cliff baseline."""
import argparse

DATASETS = {
    "thrombin": "thrombin_mmps.csv",
    "mu_opioid_receptor": "mu_opioid_receptor_mmps.csv",
    "melanocortin_receptor_4": "melanocortin_receptor_4_mmps.csv",
}

def build_parser():
    parser = argparse.ArgumentParser(description="DGNN-DDI activity-cliff baseline")
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train", help="run stratified five-fold experiments")
    train.add_argument("--model", type=str.lower, choices=["mmp", "sub"], required=True, help="MMP uses full molecules; SUB uses core/substituents")
    train.add_argument("--dataset", choices=["all"] + list(DATASETS), required=True)
    train.add_argument("--data-dir", default="data"); train.add_argument("--output-dir", default="results/dgnn_ddi")
    train.add_argument("--split-dir", default="splits", help="root containing seed_<seed> shared manifests")
    train.add_argument("--seed", type=int, choices=[0, 42, 2026], default=42); train.add_argument("--fold", type=int, choices=range(1, 6))
    train.add_argument("--hidden-dim", type=int, default=64); train.add_argument("--message-steps", type=int, default=3)
    train.add_argument("--num-blocks", type=int, default=3); train.add_argument("--dropout", type=float, default=0.2)
    train.add_argument("--learning-rate", type=float, default=1e-4); train.add_argument("--weight-decay", type=float, default=5e-4)
    train.add_argument("--batch-size", type=int, default=256); train.add_argument("--epochs", type=int, default=50)
    train.add_argument("--patience", type=int, default=20); train.add_argument("--num-workers", type=int, default=0)
    train.add_argument("--device", default="auto"); train.add_argument("--non-deterministic", action="store_true")
    train.add_argument("--overwrite", action="store_true"); train.add_argument("--validate-only", action="store_true")
    predict = sub.add_parser("predict", help="predict molecular pairs with a checkpoint")
    predict.add_argument("--checkpoint", required=True); predict.add_argument("--input-csv", required=True)
    predict.add_argument("--output-csv", required=True); predict.add_argument("--batch-size", type=int, default=256)
    predict.add_argument("--num-workers", type=int, default=0); predict.add_argument("--device", default="auto")
    return parser
