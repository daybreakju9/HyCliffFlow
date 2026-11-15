import os
import re
import subprocess

import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    average_precision_score,
    recall_score,
    roc_auc_score,
)
from utils.flow_matching import transport_mode_from_args


def _safe_name(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))


def checkpoint_path(args, fold):
    transport_mode = transport_mode_from_args(args)
    mode = {
        "none": "no_fm",
        "residual": "hrcfm",
        "abp": "abp",
        "rcfm": "rcfm",
    }[transport_mode]
    run_name = args.get("EXPERIMENT_NAME", "default")
    representation_mode = args.get("REPRESENTATION_MODE", "fused")
    if representation_mode != "fused":
        run_name = "{}_{}".format(run_name, representation_mode)
    lam = f"{float(args.get('FM_LAMDA', 0.0)):g}"
    parts = [
        args.get("RESULT_DIR", "./result"),
        _safe_name(run_name),
        _safe_name(args["MODEL"]),
        _safe_name(args["TARGET_NAME"]),
        f"seed_{int(args['RANDOM_SEED'])}",
        f"fold_{int(fold)}",
    ]
    return os.path.join(*parts, f"{mode}_lambda_{lam}_best.pt")


def fm_weight_at_epoch(target_weight, epoch, warmup_epochs=5, ramp_epochs=20):
    if target_weight <= 0 or epoch < warmup_epochs:
        return 0.0
    if ramp_epochs <= 0:
        return float(target_weight)
    progress = min(1.0, (epoch - warmup_epochs + 1) / float(ramp_epochs))
    return float(target_weight) * progress


def metrics_at_threshold(y_true, y_prob, threshold):
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    tpr = recall_score(y_true, y_pred, zero_division=0)
    tnr = tn / (tn + fp) if tn + fp else 0.0
    auc = roc_auc_score(y_true, y_prob) if np.unique(y_true).size == 2 else 0.5
    pr_auc = average_precision_score(y_true, y_prob) if np.unique(y_true).size == 2 else float(y_true.mean())
    return {
        "BA": balanced_accuracy_score(y_true, y_pred),
        "TPR": tpr,
        "TNR": tnr,
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "MCC": matthews_corrcoef(y_true, y_pred),
        "AUC": auc,
        "PR_AUC": pr_auc,
        "threshold": float(threshold),
    }


def select_validation_threshold(y_true, y_prob, objective="BA"):
    candidates = np.unique(np.concatenate(([0.01], np.linspace(0.02, 0.98, 97), [0.99], np.asarray(y_prob))))
    results = [metrics_at_threshold(y_true, y_prob, float(t)) for t in candidates]
    objective = objective.upper()
    if objective not in {"BA", "F1", "MCC"}:
        raise ValueError("threshold objective must be BA, F1, or MCC")
    return max(results, key=lambda m: (m[objective], m["BA"], m["MCC"], -abs(m["threshold"] - 0.5)))


def is_better_checkpoint(candidate, incumbent):
    if incumbent is None:
        return True
    candidate_key = (candidate["BA"], candidate["MCC"], candidate["AUC"], -candidate["BCE"])
    incumbent_key = (incumbent["BA"], incumbent["MCC"], incumbent["AUC"], -incumbent["BCE"])
    return candidate_key > incumbent_key


def git_commit_hash():
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=2,
        )
        return result.stdout.strip() or "unavailable"
    except (OSError, subprocess.SubprocessError):
        return "unavailable"


def build_transport_metadata(args, fold, latent_dim, transport_format_version=1):
    return {
        "representation_mode": args.get("REPRESENTATION_MODE", "fused"),
        "transport_mode": transport_mode_from_args(args),
        "transport_format_version": int(transport_format_version),
        "transport_condition": args.get("TRANSPORT_CONDITION", "z2d"),
        "endpoint_scale_mode": args.get("ENDPOINT_SCALE_MODE", "legacy"),
        "endpoint_alpha": float(args.get("ENDPOINT_ALPHA", 1.0)),
        "flow_t_eps": float(args.get("FLOW_T_EPS", 1e-4)),
        "metric_eps": float(args.get("METRIC_EPS", 1e-6)),
        "curvature": float(args.get("HYPERBOLIC_CURVATURE", 1.0)),
        "noise_scale": float(args.get("HYPERBOLIC_NOISE_SCALE", 0.1)),
        "transport_lambda_max": float(args.get("FM_LAMDA", 0.0)),
        "aca_lambda": float(args.get("ACA_LAMDA", 0.0)),
        "loss_contract": "convex_bce_transport_plus_aca",
        "warmup_epochs": int(args.get("FM_WARMUP_EPOCHS", 0)),
        "ramp_epochs": int(args.get("FM_RAMP_EPOCHS", 0)),
        "latent_dim": int(latent_dim),
        "seed": int(args["RANDOM_SEED"]),
        "fold": int(fold),
        "git_commit_hash": git_commit_hash(),
    }


def load_checkpoint_model_state(model, checkpoint, args):
    """Strict-load old/new checkpoints with transport-mode context."""
    if "model_state_dict" not in checkpoint:
        raise KeyError("checkpoint is missing required model_state_dict")
    current_mode = transport_mode_from_args(args)
    metadata = checkpoint.get("transport_metadata") or {}
    saved_mode = metadata.get("transport_mode")
    saved_representation = metadata.get("representation_mode", "fused")
    current_representation = args.get("REPRESENTATION_MODE", "fused")
    if saved_representation != current_representation:
        raise ValueError(
            "checkpoint representation mode {!r} does not match current mode {!r}".format(
                saved_representation, current_representation
            )
        )
    if saved_mode is not None and saved_mode != current_mode:
        raise ValueError(
            "checkpoint transport mode {!r} does not match current mode {!r}".format(
                saved_mode, current_mode
            )
        )
    try:
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            "checkpoint state is incompatible with transport mode {!r}: {}".format(
                current_mode, exc
            )
        ) from exc
    return model

