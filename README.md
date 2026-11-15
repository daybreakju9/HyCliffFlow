# HyCliffFlow: Pairwise 2D–3D Molecular Representation Learning via Hyperbolic Residual Conditional Flow Matching for Activity Cliff Prediction

[中文文档](README_zh.md)

HyCliffFlow is a research implementation for pairwise activity-cliff prediction. It combines 2D molecular graph learning, 3D relative-geometry message passing, and optional representation-space flow matching. Two model variants are provided:

- **MMP** encodes both complete molecules with 2D and 3D branches.
- **SUB** encodes the shared core in 2D and the two substituents with fused 2D-3D representations.

The primary objective is binary activity-cliff classification. Euclidean Flow Matching (FM), Hyperbolic Residual Conditional Flow Matching (HRCFM), and an Euclidean ablation (ABP) can be enabled as auxiliary objectives.

## Highlights

- Pairwise 2D-3D representation learning for activity-cliff prediction.
- Complete-molecule and core/substituent model variants.
- DGL-LifeSci GCN for 2D topology.
- Relative-displacement and distance-based 3D message passing.
- Euclidean FM, HRCFM, and ABP auxiliary learning modes.
- Deterministic RDKit conformer generation with a persistent cache.
- Stratified five-fold and repeated AXV evaluation.
- Three included target-specific molecular-pair datasets.

## Architecture

```mermaid
flowchart LR
    G["2D molecular graph"] --> E2["2D GCN encoder"]
    C["3D coordinates"] --> E3["3D geometric encoder"]
    E2 --> Z2["z2d"]
    E3 --> Z3["z3d"]
    Z2 --> F["2D-3D fusion"]
    Z3 --> F
    F --> P["Pair representation"]
    P --> Y["Activity-cliff probability"]
    Z2 --> FM["Optional FM / HRCFM / ABP"]
    Z3 --> FM
```

### 2D encoder

The 2D branch uses a DGL-LifeSci GCN and weighted-sum/max graph readout. Each atom is represented by 32 features covering element type, degree, implicit valence, hybridization, and aromaticity.

### 3D encoder

Detailed implementation: [3Dencoder.md](docs/3Dencoder.md).

The primary and default encoder is `legacy`: two bond-local residual message layers. Select `--geometry_encoder gcp_complete` explicitly for the scalar/vector local-frame comparator; it requires its own trained weights. The local-edit motivation is a hypothesis, not evidence that geometry-complete models cannot detect substitutions.

For every directed bond `i -> j`, the geometric encoder builds:

```text
concat(h_i, h_j, ||p_j - p_i||, p_j - p_i)
```

An edge MLP generates messages, destination nodes sum incoming messages, and a residual node MLP updates the representation. Gated-sum and max pooling produce the graph-level `z3d`.

The encoder uses relative coordinates, so it is independent of global translation. Because Cartesian displacement components are passed directly to an MLP, the implementation does not claim strict rotation invariance or SE(3) equivariance.

### 2D-3D fusion

```text
u = FusionMLP(concat(z2d, z3d))
```

The fused pair representation is passed to a sigmoid binary classifier.

## Model variants

### MMP: `HyCliffFlowMMP`

Implemented in [`model/mmp.py`](model/mmp.py).

Both complete molecules are encoded independently:

```text
molecule 1 -> z2d_1 + z3d_1 -> u1
molecule 2 -> z2d_2 + z3d_2 -> u2

pair = concat(u1, u2, u1 - u2, abs(u1 - u2))
```

| Component | Dimensions |
| --- | --- |
| 2D GCN | 32 -> 128 -> 256 -> 512 |
| 2D graph representation | 256 |
| 3D graph representation | 256 |
| Fused molecule representation | 256 |
| Classifier | 1024 -> 1 |

### SUB: `HyCliffFlowSUB`

Implemented in [`model/sub.py`](model/sub.py).

The shared core uses only the 2D encoder. Each substituent uses both encoders:

```text
core -> core_2d
substituent 1 -> sub1_2d + sub1_3d -> sub1
substituent 2 -> sub2_2d + sub2_3d -> sub2

pair = concat(core_2d, sub1, sub2, sub1 - sub2, abs(sub1 - sub2))
```

| Component | Dimensions |
| --- | --- |
| Core GCN | 32 -> 256 -> 512 -> 1024 |
| Core representation | 256 |
| Substituent GCN | 32 -> 64 -> 128 -> 256 |
| 2D/3D substituent representation | 64 |
| Fused substituent representation | 64 |
| Classifier | 512 -> 1024 -> 1 |

The flow-matching loss is computed only for the two substituents because the core does not use a 3D target.

## Auxiliary flow matching

The implementation is in [`utils/flow_matching.py`](utils/flow_matching.py). The detached 3D graph representation is the target, while the 2D representation is the condition:

```text
condition = z2d
target = stopgrad(z3d)
```

| Mode | Flag | Description |
| --- | --- | --- |
| HRCFM | `--transport-mode residual` | Poincare-ball geodesic interpolation; residual tangent velocity from the current point to the target |
| ABP | `--transport-mode abp` | Euclidean flow matching; target velocity `x1 - x0`. Pre-versioned checkpoints retain the legacy target `x1 - xt`. |

The total training objective is:

```text
L_total = L_weighted_BCE + FM_LAMDA * L_aux
```

The available `--transport-mode` values are `none` (default), `residual`, `rcfm`, and `abp`.

## Repository structure

```text
.
├── .gitignore
├── README.md
├── README_zh.md
├── args.py
├── main.py
├── requirements.yml
├── data/
│   ├── thrombin_mmps.csv
│   ├── mu_opioid_receptor_mmps.csv
│   └── melanocortin_receptor_4_mmps.csv
├── model/
│   ├── mmp.py
│   └── sub.py
└── utils/
    ├── data_loader.py
    ├── flow_matching.py
    ├── GCNPredictor.py
    ├── Geometriclearning_utils.py
    ├── geometry.py
    ├── model_utils.py
    ├── train.py
    └── util.py
```

| Path | Responsibility |
| --- | --- |
| [`args.py`](args.py) | Command-line arguments and runtime configuration |
| [`main.py`](main.py) | Conformer preprocessing, splitting, training, and evaluation |
| [`model/mmp.py`](model/mmp.py) | Complete-molecule pair model |
| [`model/sub.py`](model/sub.py) | Core/substituent pair model |
| [`utils/data_loader.py`](utils/data_loader.py) | Pair augmentation, graph preparation, and batching |
| [`utils/flow_matching.py`](utils/flow_matching.py) | FM, HRCFM, ABP, and Poincare-ball operations |
| [`utils/GCNPredictor.py`](utils/GCNPredictor.py) | 2D GCN wrapper and graph readout |
| [`utils/Geometriclearning_utils.py`](utils/Geometriclearning_utils.py) | 3D geometric encoder |
| [`utils/geometry.py`](utils/geometry.py) | RDKit conformer generation and cache I/O |
| [`utils/model_utils.py`](utils/model_utils.py) | Atom/bond features and DGL graph construction |
| [`utils/train.py`](utils/train.py) | Optimization, validation, checkpointing, and early stopping |
| [`utils/util.py`](utils/util.py) | Weighted BCE, metrics, and batch execution |

Runtime-generated `logs/`, `data/3d_cache/`, and Python cache files are excluded by [`.gitignore`](.gitignore).

## Installation

The supplied Conda environment targets Linux x86-64, Python 3.8, PyTorch 1.8.1 with CUDA 10.1, DGL CUDA 10.1, DGL-LifeSci 0.2.9, and RDKit 2022.09.4.

```bash
cd HyCliffFlow
conda env create -f requirements.yml
conda activate HyCliffFlow
```

Verify the installation:

```bash
python -c "import torch, dgl, dgllife, rdkit; print(torch.__version__, dgl.__version__)"
```

The pinned DGL package is CUDA-specific. For CPU-only machines or different CUDA versions, replace PyTorch and DGL with mutually compatible builds.

## Data

| Dataset | Pairs | Positive | Negative |
| --- | ---: | ---: | ---: |
| thrombin | 4,725 | 317 | 4,408 |
| mu_opioid_receptor | 7,316 | 219 | 7,097 |
| melanocortin_receptor_4 | 5,861 | 111 | 5,750 |

Each `data/<target_name>_mmps.csv` file contains:

| Columns | Meaning |
| --- | --- |
| `molregno1`, `molregno2` | Molecule identifiers |
| `smiles1`, `smiles2` | Complete molecule SMILES |
| `substituent1`, `substituent2` | Matched substituent SMILES |
| `core` | Shared molecular core |
| `standard_value_1`, `standard_value_2` | Original activity values |
| `pKi_1`, `pKi_2` | Transformed activity values |
| `delta` | Pairwise activity difference |
| `label` | Binary activity-cliff label |

Training data are augmented by swapping the two complete molecules in MMP mode or the two substituents in SUB mode.

## Usage

The executable entry point currently processes all three included targets sequentially.

### Baselines

```bash
python main.py --model mmp --random_seed 42
python main.py --model sub --random_seed 42
```

### Flow-matching modes

```bash
# Euclidean FM
python main.py --model mmp --transport-mode abp --FM_lamda 0.1 --random_seed 42

# HRCFM
python main.py --model mmp --transport-mode residual --FM_lamda 0.1 --random_seed 42

# ABP ablation
python main.py --model mmp --transport-mode abp --FM_lamda 0.1 --random_seed 42
```

All three modes also support `--model sub`.

### AXV

```bash
python main.py --model mmp --split_mode axv --axv_p 5 --axv_repeats 10 --random_seed 42
```

> [!IMPORTANT]
> `--target_name` is parsed by `args.py`, but the executable block at the bottom of `main.py` replaces it with the three included targets. To run one target, change that list or call `main(config)` with a single string in `config["TARGET_NAME"]`.

## Command-line options

| Argument | Default | Description |
| --- | --- | --- |
| `--model` | `mmp` | `mmp` or `sub` |
| `--target_name` | `thrombin` | Dataset target; see the multi-target note above |
| `--random_seed` | Random integer | Data-split and training seed |
| `--batch_size` | `64` | Batch size |
| `--early_stopping_patience` | `80` | Validation patience |
| `--weight_decay` | `0.001` | Adam weight decay |
| `--drop_out` | `0.2` | Dropout probability |
| `--device` | `cuda:0` if available, otherwise `cpu` | Torch device |
| `--transport-mode` | `none` | `none`, `residual`, `rcfm`, or `abp` |
| `--FM_lamda` | `0.1` | Auxiliary-loss weight |
| `--split_mode` | `fivefold` | `fivefold` or `axv` |
| `--axv_p` | `5` | AXV held-out compound-pool denominator |
| `--axv_repeats` | `10` | Number of AXV repeats |
| `--conformer_seed` | `20260415` | RDKit conformer seed |
| `--conformer_version` | `rdkit_etkdg_v1` | Cache version |
| `--conformer_cache_dir` | `./data/3d_cache` | Cache directory |
| `--rebuild_conformer_cache` | Off | Rebuild conformers |

## Training and evaluation

### Five-fold

- Stratified five-fold split with shuffling.
- One fold is held out for testing.
- Ten percent of the remaining data are used for validation.
- A non-stratified validation fallback is used when a class is too small.
- Class weights are recomputed from each training split.

### AXV

- Approximately `1 / axv_p` of unique compounds form the held-out pool.
- Pairs with no held-out molecules are used for training.
- **Compound-out** contains pairs with exactly one held-out molecule.
- **Both-out** contains pairs with two held-out molecules.
- Results are averaged across repeated seeded splits.

### Optimization and metrics

- Adam, learning rate `0.001`.
- Up to `1000` epochs.
- Class-weighted binary cross entropy.
- Early stopping on validation loss.
- Metrics: BA, TPR, TNR, F1, MCC, and ROC-AUC.
- Main evaluation threshold: `0.5`.

## 3D conformer cache

Before training, `main.py` canonicalizes unique structures and precomputes RDKit conformers. Cache keys include fragment type, canonical SMILES, conformer version, and seed.

The cache is stored in `data/3d_cache/` and is intentionally ignored by Git. MMP caches complete molecules; SUB caches substituents and builds the shared core without 3D coordinates.

The implementation detects missing, failed, corrupted, or atom-count-mismatched cache records and reports explicit errors. Force regeneration with:

```bash
python main.py --rebuild_conformer_cache
```

## Outputs

The best validation checkpoint is saved as:

```text
result/<model>_<target_name>.tar
```

Training progress, conformer statistics, validation losses, and evaluation metrics are printed to standard output. Runtime logs can be placed under `logs/`; that directory is ignored by Git.

## Reproducibility notes

- Pass an explicit `--random_seed` because its default is generated randomly at startup.
- Keep `--conformer_seed` and `--conformer_version` fixed.
- Record the model variant, flow mode, split mode, and dependency environment.
- The current `requirements.yml` pins an older CUDA software stack; environment changes may affect reproducibility.

## Troubleshooting

### Missing DGL or DGL-LifeSci

Activate the Conda environment and verify that DGL matches the installed PyTorch and CUDA versions.

### Missing `graph.ndata["pos"]`

Run training through `main.py` so conformer preprocessing occurs before graph loading. Check `--conformer_cache_dir`.

### Conformer failure

Inspect the `[3D]` error, validate the SMILES, and rebuild the cache after changing RDKit or conformer settings.

### CUDA/shared-library errors

Use a driver compatible with the pinned CUDA 10.1 stack, or install matching PyTorch and DGL builds for the current platform.
