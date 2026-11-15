"""Configuration loading and reproducible run identity validation."""

import hashlib
import json
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PACKAGE_ROOT / "configs" / "painn.json"
VALID_DATASETS = (
    "thrombin",
    "mu_opioid_receptor",
    "melanocortin_receptor_4",
)
VALID_SEEDS = (42, 0, 2026)
VALID_FOLDS = (1, 2, 3, 4, 5)
CONFIG_SECTIONS = {"model", "training", "data", "experiment", "output"}
PAIR_FUSIONS = {"mmp": "sum_absdiff_product", "sub": "core_sub1_sub2_concat"}


def model_variant(config):
    variant = config["model"].get("variant", "mmp")
    if variant not in PAIR_FUSIONS:
        raise ValueError("model.variant must be 'mmp' or 'sub'")
    return variant


def conformer_cache_path(config, root):
    data = config["data"]
    directory = Path(data["conformer_cache_dir"])
    if model_variant(config) == "sub":
        directory = Path(data.get("substituent_cache_dir", directory.with_name("substituent")))
    return root / directory


def stable_hash(value):
    """Return a deterministic SHA-256 hash for JSON-compatible data."""
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_run_identity(dataset, seed, fold):
    if dataset not in VALID_DATASETS:
        raise ValueError("unknown dataset {!r}; expected one of {}".format(dataset, VALID_DATASETS))
    if int(seed) not in VALID_SEEDS:
        raise ValueError("unknown seed {!r}; expected one of {}".format(seed, VALID_SEEDS))
    if int(fold) not in VALID_FOLDS:
        raise ValueError("unknown fold {!r}; expected one of {}".format(fold, VALID_FOLDS))
    return dataset, int(seed), int(fold)


def _validate_config(config):
    unknown = set(config) - CONFIG_SECTIONS
    if unknown:
        raise ValueError("unknown config section(s): {}".format(", ".join(sorted(unknown))))
    missing = CONFIG_SECTIONS - set(config)
    if missing:
        raise ValueError("missing config section(s): {}".format(", ".join(sorted(missing))))

    model = config["model"]
    if model.get("pretrained") is not False:
        raise ValueError("model.pretrained must be false for the PaiNN baseline")
    if model.get("pooling") != "mean":
        raise ValueError("model.pooling must be 'mean' for the main baseline")
    fusion = PAIR_FUSIONS[model_variant(config)]
    if model.get("pair_fusion") != fusion:
        raise ValueError("model.pair_fusion must be {!r}".format(fusion))
    if float(model.get("cutoff", 0.0)) <= 0.0:
        raise ValueError("model.cutoff must be positive")
    for key in ("n_atom_basis", "n_interactions", "n_rbf"):
        if int(model.get(key, 0)) <= 0:
            raise ValueError("model.{} must be positive".format(key))

    experiment = config["experiment"]
    if tuple(experiment.get("seeds", ())) != VALID_SEEDS:
        raise ValueError("experiment.seeds must be {}".format(VALID_SEEDS))
    if tuple(experiment.get("folds", ())) != VALID_FOLDS:
        raise ValueError("experiment.folds must be {}".format(VALID_FOLDS))
    if tuple(experiment.get("datasets", ())) != VALID_DATASETS:
        raise ValueError("experiment.datasets must be {}".format(VALID_DATASETS))
    return config


def load_config(path=DEFAULT_CONFIG_PATH):
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    return _validate_config(config)

