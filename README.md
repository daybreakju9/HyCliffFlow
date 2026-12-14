# HyCliffFlow: Hyperbolic Flow-Guided Molecular Representation Learning for Activity Cliff Prediction

HyCliffFlow combines 2D molecular topology and 3D geometry for activity cliff prediction, with Riemannian flow matching in hyperbolic space as optional auxiliary supervision. The repository supports matched molecular pair (MMP) and core–substituent (SUB) variants.

[中文文档](README_zh.md)

## Quick start

Run from the repository root:

```bash
conda env create -f requirements.yml
conda activate HyCliffFlow

# Extract the conformer cache
python -m zipfile -e data/3d_cache/rdkit_etkdg_v1.zip data/3d_cache/rdkit_etkdg_v1

# MMP without flow matching
python main.py --model mmp --random_seed 42

# SUB with RCFM
python main.py --model sub --transport-mode rcfm --FM_lamda 0.5 --random_seed 42
```

`main.py` runs Thrombin, MOR, and MC4R sequentially; this list overrides the command-line `--target_name`. Checkpoints are saved under `result/` and are not included in the repository.

## Project structure

```text
HyCliffFlow/
├── args.py                     # Argument configuration
├── main.py                     # Training and evaluation
├── requirements.yml            # Conda environment
├── data/
│   ├── *_mmps.csv               # Molecular pairs for three targets
│   └── 3d_cache/rdkit_etkdg_v1.zip
├── model/
│   ├── mmp.py                  # Complete-molecule pair model
│   └── sub.py                  # Core/substituent model
├── utils/                      # Data loading, geometry, flow matching, training, and splits
└── baseline/
    ├── ACGCN/
    ├── DGNN-DDI/
    ├── ECFP-MLP/
    ├── GRU/
    ├── LSTM/
    ├── MPNN/
    ├── PaiNN/
    └── retrain_inputs/          # Fixed baseline data, five-fold splits, and checksums
```

Baseline entry points: `main.py` for ACGCN and DGNN-DDI; `run_acnet.py` for ECFP-MLP, GRU, and LSTM; `run_baseline.py` for MPNN; and `run_painn.py` for PaiNN. PaiNN supports MMP and SUB. Check each entry point's `--help` for its options.

The repository includes source code, default configurations, fixed inputs, and the conformer-cache ZIP. Weights, logs, experiment outputs, and generated fingerprint/feature caches are excluded from Git.

## Common arguments

| Argument | Default | Meaning |
| --- | --- | --- |
| `--model` | `mmp` | Complete-molecule pairs (`mmp`) or core/substituent inputs (`sub`) |
| `--representation-mode` | `fused` | Fused 2D–3D (`fused`), 2D only (`pure2d`), or 3D only (`pure3d`) |
| `--geometry_encoder` | `legacy` | 3D encoder: `legacy` or `gcp_complete` |
| `--transport-mode` | `none` | Disabled (`none`), hyperbolic residual (`residual`), hyperbolic flow matching (`rcfm`), or Euclidean flow matching (`abp`) |
| `--FM_lamda` | `0.0` | BCE/transport mixing weight in `[0, 1]` |
| `--random_seed` | Random integer | Data-split and training seed; set explicitly for reproducibility |
| `--device` | `cuda:0` if available, otherwise `cpu` | Execution device |
| `--batch_size` | `64` | Batch size |
| `--learning_rate` | `0.001` | Learning rate |
| `--early_stopping_patience` | `25` | Patience for unimproved validation metrics |
| `--split_mode` | `fivefold` | Five-fold evaluation (`fivefold`) or compound holdout (`axv`) |
| `--validation_fraction` | `0.2` | Validation fraction of the remaining five-fold data |
| `--threshold_objective` | `BA` | Validation threshold objective: `BA`, `F1`, or `MCC` |
| `--export_splits` | Off | Export actual five-fold manifests to `--split_output_dir` (default `./splits`) |
| `--conformer_cache_dir` | `./data/3d_cache` | Conformer-cache root |
| `--rebuild_conformer_cache` | Off | Regenerate conformer records |
| `--result_dir` | `./result` | Checkpoint output root |
| `--experiment_name` | `optimized` | Experiment subdirectory name |

`pure2d` and `pure3d` require `--transport-mode none --FM_lamda 0`. See `python main.py --help` for all arguments.
