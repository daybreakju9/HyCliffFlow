import math

import torch
import torch.nn as nn


TRANSPORT_MODES = {"none", "residual", "rcfm", "abp"}
CONDITION_MODES = {"z2d", "none", "shuffled_z2d"}
ENDPOINT_SCALE_MODES = {"legacy", "dim_normalized"}


def _safe_norm(x, dim=-1, keepdim=True, eps=1e-15):
    return torch.clamp(torch.norm(x, dim=dim, keepdim=keepdim), min=eps)


def _count(stats, key, mask):
    if stats is None:
        return
    stats[key + "_count"] = stats.get(key + "_count", 0) + int(mask.detach().sum().item())
    stats[key + "_total"] = stats.get(key + "_total", 0) + int(mask.numel())


def _artanh(x, eps=1e-5, stats=None):
    _count(stats, "logmap_clamp", (x <= -1 + eps) | (x >= 1 - eps))
    x = torch.clamp(x, min=-1 + eps, max=1 - eps)
    return 0.5 * (torch.log1p(x) - torch.log1p(-x))


def _project_to_ball(x, c, eps=1e-5, stats=None, clamp_name="expmap_clamp"):
    radius = 1.0 / (c ** 0.5)
    norm = _safe_norm(x)
    max_norm = radius - eps
    _count(stats, clamp_name, norm > max_norm)
    factor = torch.clamp(max_norm / norm, max=1.0)
    return x * factor


def _lambda_x(x, c, eps=1e-5):
    x2 = torch.sum(x * x, dim=-1, keepdim=True)
    return 2.0 / torch.clamp(1.0 - c * x2, min=eps)


def _mobius_add(x, y, c, eps=1e-15, stats=None, clamp_name="expmap_clamp"):
    x2 = torch.sum(x * x, dim=-1, keepdim=True)
    y2 = torch.sum(y * y, dim=-1, keepdim=True)
    xy = torch.sum(x * y, dim=-1, keepdim=True)
    num = (1 + 2 * c * xy + c * y2) * x + (1 - c * x2) * y
    denom = 1 + 2 * c * xy + (c ** 2) * x2 * y2
    return _project_to_ball(
        num / denom.clamp_min(eps), c, stats=stats, clamp_name=clamp_name
    )


def _expmap0(v, c, clip_norm=None, stats=None):
    if clip_norm is not None:
        v_norm = _safe_norm(v)
        _count(stats, "expmap_clamp", v_norm > clip_norm)
        v = v * torch.clamp(clip_norm / v_norm, max=1.0)
    sqrt_c = c ** 0.5
    v_norm = _safe_norm(v)
    y = torch.tanh(sqrt_c * v_norm) * v / (sqrt_c * v_norm)
    return _project_to_ball(y, c, stats=stats)


def _logmap0(y, c, stats=None):
    y = _project_to_ball(y, c, stats=stats, clamp_name="logmap_clamp")
    sqrt_c = c ** 0.5
    y_norm = _safe_norm(y)
    return _artanh(sqrt_c * y_norm, stats=stats) * y / (sqrt_c * y_norm)


def _expmap(x, v, c, clip_norm=None, stats=None):
    if clip_norm is not None:
        v_norm = _safe_norm(v)
        _count(stats, "expmap_clamp", v_norm > clip_norm)
        v = v * torch.clamp(clip_norm / v_norm, max=1.0)
    sqrt_c = c ** 0.5
    v_norm = _safe_norm(v)
    lam = _lambda_x(x, c)
    second = torch.tanh(sqrt_c * lam * v_norm / 2.0) * v / (sqrt_c * v_norm)
    return _mobius_add(x, second, c, stats=stats)


def _logmap(x, y, c, stats=None):
    x = _project_to_ball(x, c, stats=stats, clamp_name="logmap_clamp")
    y = _project_to_ball(y, c, stats=stats, clamp_name="logmap_clamp")
    sqrt_c = c ** 0.5
    sub = _mobius_add(-x, y, c, stats=stats, clamp_name="logmap_clamp")
    sub_norm = _safe_norm(sub)
    lam = _lambda_x(x, c)
    return (2.0 / (sqrt_c * lam)) * _artanh(
        sqrt_c * sub_norm, stats=stats
    ) * sub / sub_norm


def should_compute_transport(training, mode):
    return bool(training and mode != "none")


def transport_mode_from_args(args):
    if "TRANSPORT_MODE" in args:
        mode = args["TRANSPORT_MODE"]
        if mode not in TRANSPORT_MODES:
            raise ValueError("Unsupported transport mode: {}".format(mode))
        return mode
    enabled = []
    if args.get("USE_HRCFM"):
        enabled.append("residual")
    if args.get("USE_ABP"):
        enabled.append("abp")
    if args.get("USE_FM") and not enabled:
        enabled.append("abp")
    if len(enabled) > 1:
        raise ValueError("multiple legacy transport flags are not allowed")
    return enabled[0] if enabled else "none"


def _boundary_values(point, curvature):
    return (curvature * point.detach().pow(2).sum(dim=-1)).cpu().tolist()


def _batch_diagnostics(mode, t, target, prediction, residual=None,
                       boundary_points=None, numerical_stats=None):
    t_flat = t.detach().reshape(-1)
    target_norm = target.detach().norm(dim=-1)
    pred_norm = prediction.detach().norm(dim=-1)
    error_norm = (prediction.detach() - target.detach()).norm(dim=-1)
    internal_bins = []
    for index in range(5):
        upper_inclusive = index == 4
        lower = index / 5.0
        upper = (index + 1) / 5.0
        mask = (t_flat >= lower) & (
            (t_flat <= upper) if upper_inclusive else (t_flat < upper)
        )
        internal_bins.append({
            "count": int(mask.sum().item()),
            "target_norm_sum": float(target_norm[mask].sum().item()),
            "error_norm_sum": float(error_norm[mask].sum().item()),
        })
    result = {
        "mode": mode,
        "_sample_count": int(t_flat.numel()),
        "_t_sum": float(t_flat.sum().item()),
        "_min_t": float(t_flat.min().item()),
        "_max_t": float(t_flat.max().item()),
        "_target_norm_sum": float(target_norm.sum().item()),
        "_pred_norm_sum": float(pred_norm.sum().item()),
        "_residual_norm_sum": 0.0 if residual is None else float(
            residual.detach().norm(dim=-1).sum().item()
        ),
        "_residual_count": 0 if residual is None else int(t_flat.numel()),
        "_bins": internal_bins,
        "_boundary_values": {},
    }
    if boundary_points:
        for name, values in boundary_points.items():
            result["_boundary_values"][name] = values
    numerical_stats = numerical_stats or {}
    for name in ("metric_clamp", "expmap_clamp", "logmap_clamp"):
        result["_" + name + "_count"] = numerical_stats.get(name + "_count", 0)
        result["_" + name + "_total"] = numerical_stats.get(name + "_total", 0)
    return merge_transport_diagnostics([result])


def _describe(values):
    if not values:
        return {}
    tensor = torch.tensor(values, dtype=torch.float64)
    return {
        "mean": float(tensor.mean().item()),
        "std": float(tensor.std(unbiased=False).item()),
        "p50": float(torch.quantile(tensor, 0.50).item()),
        "p90": float(torch.quantile(tensor, 0.90).item()),
        "p95": float(torch.quantile(tensor, 0.95).item()),
        "p99": float(torch.quantile(tensor, 0.99).item()),
        "max": float(tensor.max().item()),
    }


def merge_transport_diagnostics(items):
    items = [item for item in items if item]
    if not items:
        return {}
    count = sum(item.get("_sample_count", item.get("sample_count", 0)) for item in items)
    if count == 0:
        return {}
    merged = {
        "mode": items[0].get("mode", "unknown"),
        "_sample_count": count,
        "_t_sum": sum(item.get("_t_sum", 0.0) for item in items),
        "_min_t": min(item.get("_min_t", item.get("min_t", 1.0)) for item in items),
        "_max_t": max(item.get("_max_t", item.get("max_t", 0.0)) for item in items),
        "_target_norm_sum": sum(item.get("_target_norm_sum", 0.0) for item in items),
        "_pred_norm_sum": sum(item.get("_pred_norm_sum", 0.0) for item in items),
        "_residual_norm_sum": sum(item.get("_residual_norm_sum", 0.0) for item in items),
        "_residual_count": sum(item.get("_residual_count", 0) for item in items),
        "_bins": [],
        "_boundary_values": {},
    }
    for index in range(5):
        bin_items = [item.get("_bins", [])[index] for item in items if len(item.get("_bins", [])) == 5]
        merged["_bins"].append({
            "count": sum(entry["count"] for entry in bin_items),
            "target_norm_sum": sum(entry["target_norm_sum"] for entry in bin_items),
            "error_norm_sum": sum(entry["error_norm_sum"] for entry in bin_items),
        })
    boundary_names = set()
    for item in items:
        boundary_names.update(item.get("_boundary_values", {}).keys())
    for name in boundary_names:
        merged["_boundary_values"][name] = []
        for item in items:
            merged["_boundary_values"][name].extend(item.get("_boundary_values", {}).get(name, []))
    for name in ("metric_clamp", "expmap_clamp", "logmap_clamp"):
        merged["_" + name + "_count"] = sum(item.get("_" + name + "_count", 0) for item in items)
        merged["_" + name + "_total"] = sum(item.get("_" + name + "_total", 0) for item in items)

    merged.update({
        "sample_count": count,
        "mean_t": merged["_t_sum"] / count,
        "min_t": merged["_min_t"],
        "max_t": merged["_max_t"],
        "mean_target_velocity_norm": merged["_target_norm_sum"] / count,
        "mean_pred_velocity_norm": merged["_pred_norm_sum"] / count,
        "mean_residual_norm": (
            merged["_residual_norm_sum"] / merged["_residual_count"]
            if merged["_residual_count"] else 0.0
        ),
        "time_bins": [],
        "boundary": {
            name: _describe(values)
            for name, values in merged["_boundary_values"].items()
        },
    })
    for entry in merged["_bins"]:
        bin_count = entry["count"]
        merged["time_bins"].append({
            "count": bin_count,
            "target_norm": entry["target_norm_sum"] / bin_count if bin_count else 0.0,
            "prediction_error": entry["error_norm_sum"] / bin_count if bin_count else 0.0,
        })
    for name in ("metric_clamp", "expmap_clamp", "logmap_clamp"):
        total = merged["_" + name + "_total"]
        merged[name + "_rate"] = merged["_" + name + "_count"] / total if total else 0.0
    return merged


class RepresentationFMModule(nn.Module):
    """Conditional transport in representation space.

    Hyperbolic predictions are coordinate vectors anchored at ``h_t``. The 3D
    endpoint is detached so the auxiliary objective does not move its encoder.
    """

    def __init__(self, emb_dim, cond_dim=None, dropout=0.2, mode=None,
                 geometry="euclidean", hyperbolic_c=1.0,
                 hyperbolic_noise_scale=0.1, hyperbolic_clip_norm=5.0,
                 hyperbolic_metric_weight=False, representation_scale=0.1,
                 condition_mode="z2d", endpoint_scale_mode="legacy",
                 endpoint_alpha=1.0, flow_t_eps=1e-4, metric_eps=1e-6):
        super().__init__()
        if mode is None:
            mode = {"hyperbolic": "residual", "euclidean": "abp", "abp": "abp"}.get(geometry, geometry)
        if mode not in TRANSPORT_MODES:
            raise ValueError("Unsupported transport mode: {}".format(mode))
        if condition_mode not in CONDITION_MODES:
            raise ValueError("Unsupported transport condition: {}".format(condition_mode))
        if endpoint_scale_mode not in ENDPOINT_SCALE_MODES:
            raise ValueError("Unsupported endpoint scale mode: {}".format(endpoint_scale_mode))
        if hyperbolic_c <= 0 or hyperbolic_noise_scale <= 0 or hyperbolic_clip_norm <= 0:
            raise ValueError("hyperbolic parameters must be positive")
        if endpoint_alpha <= 0 or flow_t_eps <= 0 or flow_t_eps >= 1 or metric_eps <= 0:
            raise ValueError("endpoint_alpha and eps values must be positive, with flow_t_eps < 1")
        self.emb_dim = emb_dim
        self.cond_dim = emb_dim if cond_dim is None else cond_dim
        self.mode = mode
        self.geometry = geometry
        self.hyperbolic_c = hyperbolic_c
        self.hyperbolic_noise_scale = hyperbolic_noise_scale
        self.hyperbolic_clip_norm = hyperbolic_clip_norm
        self.hyperbolic_metric_weight = hyperbolic_metric_weight
        self.representation_scale = representation_scale
        self.condition_mode = condition_mode
        self.endpoint_scale_mode = endpoint_scale_mode
        self.endpoint_alpha = endpoint_alpha
        self.flow_t_eps = flow_t_eps
        self.metric_eps = metric_eps
        self._use_legacy_transport = False
        self.register_buffer(
            "_transport_format_version", torch.tensor(1, dtype=torch.int64)
        )
        self.condition_norm = nn.LayerNorm(self.cond_dim, elementwise_affine=False)
        self.target_norm = nn.LayerNorm(emb_dim, elementwise_affine=False)
        self.time_mlp = nn.Sequential(
            nn.Linear(1, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim)
        )
        self.cond_proj = nn.Linear(self.cond_dim, emb_dim)
        self.velocity_net = nn.Sequential(
            nn.Linear(emb_dim * 3, emb_dim), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(emb_dim, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim),
        )
        # Keep the legacy learned endpoint projection so residual/ABP
        # checkpoints with ``target_proj.*`` keys still strict-load. Fresh
        # models use the new normalized endpoint unless an old state dict is
        # detected by ``_load_from_state_dict``.
        if self.mode in ("residual", "abp"):
            self.target_proj = nn.Sequential(
                nn.Linear(emb_dim, emb_dim),
                nn.SiLU(),
                nn.Linear(emb_dim, emb_dim),
            )

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict,
        missing_keys, unexpected_keys, error_msgs,
    ):
        version_key = prefix + "_transport_format_version"
        serialized_version = state_dict.get(version_key)
        self._use_legacy_transport = (
            serialized_version is None or int(serialized_version.item()) == 0
        )
        if serialized_version is None:
            # Version 0 denotes the pre-versioned implementation. Persisting
            # zero ensures load -> save -> load keeps the legacy equations.
            state_dict[version_key] = torch.zeros_like(
                self._transport_format_version
            )
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def _scaled_target(self, target_3d_repr):
        detached = target_3d_repr.detach()
        if self._use_legacy_transport:
            if hasattr(self, "target_proj"):
                return self.target_proj(detached)
            return detached
        normalized = self.target_norm(detached)
        if self.endpoint_scale_mode == "legacy":
            return 0.1 * normalized
        return self.endpoint_alpha * normalized / math.sqrt(normalized.shape[-1])

    def _condition_input(self, condition_repr):
        if self._use_legacy_transport:
            return condition_repr
        if self.condition_mode == "none":
            condition_repr = torch.zeros_like(condition_repr)
        elif self.condition_mode == "shuffled_z2d" and self.training:
            condition_repr = condition_repr[torch.randperm(condition_repr.shape[0], device=condition_repr.device)]
        return self.condition_norm(condition_repr)

    def _predict(self, state, t, condition_repr):
        return self.velocity_net(torch.cat([
            state, self.time_mlp(t), self.cond_proj(self._condition_input(condition_repr))
        ], dim=1))

    def _forward_hyperbolic(self, condition_repr, target_3d_repr, exact_velocity):
        c = self.hyperbolic_c
        stats = {}
        u1 = self._scaled_target(target_3d_repr)
        h1 = _expmap0(u1, c, clip_norm=self.hyperbolic_clip_norm, stats=stats)
        u0 = torch.randn_like(u1) * self.hyperbolic_noise_scale
        h0 = _expmap0(u0, c, clip_norm=self.hyperbolic_clip_norm, stats=stats)
        t = torch.rand(h1.size(0), 1, device=h1.device, dtype=h1.dtype)
        if exact_velocity:
            t = t * (1.0 - self.flow_t_eps)
        v01 = _logmap(h0, h1, c, stats=stats)
        ht = _expmap(h0, t * v01, c, clip_norm=self.hyperbolic_clip_norm, stats=stats)
        residual = _logmap(ht, h1, c, stats=stats)
        target = residual
        if exact_velocity:
            target = residual / (1.0 - t).clamp_min(self.flow_t_eps)
        # The network emits coordinates in T_ht, even though Log_0(ht) is its
        # state encoding. These coordinates share the ball's ambient basis.
        pred = self._predict(_logmap0(ht, c, stats=stats), t, condition_repr)
        diff = pred - target
        if exact_velocity:
            radius_sq = ht.pow(2).sum(dim=-1, keepdim=True)
            raw_denom = 1.0 - c * radius_sq
            metric_mask = raw_denom < self.metric_eps
            stats["metric_clamp_count"] = int(metric_mask.detach().sum().item())
            stats["metric_clamp_total"] = int(metric_mask.numel())
            lam = 2.0 / raw_denom.clamp_min(self.metric_eps)
            loss = (lam.pow(2) * diff.pow(2).sum(dim=-1, keepdim=True)).mean()
        else:
            # Remaining geodesic displacement, NOT the exact path velocity.
            loss = diff.pow(2).mean()
        boundaries = {
            "h0": _boundary_values(h0, c),
            "ht": _boundary_values(ht, c),
            "h1": _boundary_values(h1, c),
        }
        return loss, _batch_diagnostics(
            self.mode, t, target, pred, residual=residual,
            boundary_points=boundaries, numerical_stats=stats,
        )

    def _forward_abp(self, condition_repr, target_3d_repr):
        x1 = self._scaled_target(target_3d_repr)
        x0 = torch.randn_like(x1) * self.hyperbolic_noise_scale
        t = torch.rand(x1.size(0), 1, device=x1.device, dtype=x1.dtype)
        xt = (1.0 - t) * x0 + t * x1
        target = x1 - xt if self._use_legacy_transport else self.linear_path_velocity(x0, x1)
        pred = self._predict(xt, t, condition_repr)
        return (pred - target).pow(2).mean(), _batch_diagnostics(
            self.mode, t, target, pred, residual=x1 - xt
        )

    @staticmethod
    def linear_path_velocity(x0, x1):
        return x1 - x0

    def forward(self, condition_repr, target_3d_repr):
        if condition_repr.shape[-1] != self.cond_dim or target_3d_repr.shape[-1] != self.emb_dim:
            raise ValueError("transport representation dimensions do not match the configured module")
        if self.mode == "residual":
            return self._forward_hyperbolic(condition_repr, target_3d_repr, exact_velocity=False)
        if self.mode == "rcfm":
            return self._forward_hyperbolic(condition_repr, target_3d_repr, exact_velocity=True)
        if self.mode == "abp":
            return self._forward_abp(condition_repr, target_3d_repr)
        raise ValueError("transport mode 'none' must be skipped by the owning model")
