import torch
import torch.nn as nn
import torch.nn.functional as F


def _safe_norm(x, dim=-1, keepdim=True, eps=1e-15):
    return torch.clamp(torch.norm(x, dim=dim, keepdim=keepdim), min=eps)


def _artanh(x, eps=1e-5):
    x = torch.clamp(x, min=-1 + eps, max=1 - eps)
    return 0.5 * (torch.log1p(x) - torch.log1p(-x))


def _project_to_ball(x, c, eps=1e-5):
    radius = 1.0 / (c ** 0.5)
    norm = _safe_norm(x)
    max_norm = radius - eps
    factor = torch.clamp(max_norm / norm, max=1.0)
    return x * factor


def _lambda_x(x, c, eps=1e-5):
    x2 = torch.sum(x * x, dim=-1, keepdim=True)
    return 2.0 / torch.clamp(1.0 - c * x2, min=eps)


def _mobius_add(x, y, c, eps=1e-15):
    x2 = torch.sum(x * x, dim=-1, keepdim=True)
    y2 = torch.sum(y * y, dim=-1, keepdim=True)
    xy = torch.sum(x * y, dim=-1, keepdim=True)

    num = (1 + 2 * c * xy + c * y2) * x + (1 - c * x2) * y
    denom = 1 + 2 * c * xy + (c ** 2) * x2 * y2
    return _project_to_ball(num / denom.clamp_min(eps), c)


def _expmap0(v, c, clip_norm=None):
    if clip_norm is not None:
        v_norm = _safe_norm(v)
        factor = torch.clamp(clip_norm / v_norm, max=1.0)
        v = v * factor

    sqrt_c = c ** 0.5
    v_norm = _safe_norm(v)
    y = torch.tanh(sqrt_c * v_norm) * v / (sqrt_c * v_norm)
    return _project_to_ball(y, c)


def _logmap0(y, c):
    y = _project_to_ball(y, c)
    sqrt_c = c ** 0.5
    y_norm = _safe_norm(y)
    return _artanh(sqrt_c * y_norm) * y / (sqrt_c * y_norm)


def _expmap(x, v, c, clip_norm=None):
    if clip_norm is not None:
        v_norm = _safe_norm(v)
        factor = torch.clamp(clip_norm / v_norm, max=1.0)
        v = v * factor

    sqrt_c = c ** 0.5
    v_norm = _safe_norm(v)
    lam = _lambda_x(x, c)

    second = torch.tanh(sqrt_c * lam * v_norm / 2.0) * v / (sqrt_c * v_norm)
    y = _mobius_add(x, second, c)
    return _project_to_ball(y, c)


def _logmap(x, y, c):
    x = _project_to_ball(x, c)
    y = _project_to_ball(y, c)

    sqrt_c = c ** 0.5
    sub = _mobius_add(-x, y, c)
    sub_norm = _safe_norm(sub)
    lam = _lambda_x(x, c)

    return (2.0 / (sqrt_c * lam)) * _artanh(sqrt_c * sub_norm) * sub / sub_norm


class RepresentationFMModule(nn.Module):
    """
    Conditional flow matching in representation space.

    condition_repr is the 2D graph-level representation. target_3d_repr is
    detached so the auxiliary objective regularizes the conditional velocity
    field without moving the 3D encoder target.
    """
    def __init__(
        self,
        emb_dim,
        cond_dim=None,
        dropout=0.2,
        geometry="euclidean",
        hyperbolic_c=1.0,
        hyperbolic_noise_scale=0.1,
        hyperbolic_clip_norm=5.0,
        hyperbolic_metric_weight=False,
    ):
        super().__init__()
        self.emb_dim = emb_dim
        self.cond_dim = emb_dim if cond_dim is None else cond_dim
        self.geometry = geometry
        self.hyperbolic_c = hyperbolic_c
        self.hyperbolic_noise_scale = hyperbolic_noise_scale
        self.hyperbolic_clip_norm = hyperbolic_clip_norm
        self.hyperbolic_metric_weight = hyperbolic_metric_weight

        self.time_mlp = nn.Sequential(
            nn.Linear(1, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )
        self.cond_proj = nn.Linear(self.cond_dim, emb_dim)
        self.velocity_net = nn.Sequential(
            nn.Linear(emb_dim * 3, emb_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(emb_dim, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )
        if self.geometry in ("hyperbolic", "abp"):
            self.target_proj = nn.Sequential(
                nn.Linear(emb_dim, emb_dim),
                nn.SiLU(),
                nn.Linear(emb_dim, emb_dim),
            )

    def _forward_euclidean(self, condition_repr, target_3d_repr):
        x1 = target_3d_repr.detach()
        x0 = torch.randn_like(x1)
        t = torch.rand(x1.size(0), 1, device=x1.device, dtype=x1.dtype)
        xt = (1.0 - t) * x0 + t * x1

        t_emb = self.time_mlp(t)
        c_emb = self.cond_proj(condition_repr)
        pred_v = self.velocity_net(torch.cat([xt, t_emb, c_emb], dim=1))
        true_v = x1 - x0

        return F.mse_loss(pred_v, true_v)

    def _forward_hyperbolic(self, condition_repr, target_3d_repr):
        c = self.hyperbolic_c

        z3d = target_3d_repr.detach()
        u1 = self.target_proj(z3d)
        h1 = _expmap0(u1, c, clip_norm=self.hyperbolic_clip_norm)

        u0 = torch.randn_like(u1) * self.hyperbolic_noise_scale
        h0 = _expmap0(u0, c, clip_norm=self.hyperbolic_clip_norm)

        t = torch.rand(h1.size(0), 1, device=h1.device, dtype=h1.dtype)

        v01 = _logmap(h0, h1, c)
        ht = _expmap(h0, t * v01, c, clip_norm=self.hyperbolic_clip_norm)
        true_v = _logmap(ht, h1, c)
        ht_euclidean = _logmap0(ht, c)

        t_emb = self.time_mlp(t)
        c_emb = self.cond_proj(condition_repr)
        pred_v = self.velocity_net(torch.cat([ht_euclidean, t_emb, c_emb], dim=1))

        loss_per_dim = (pred_v - true_v) ** 2
        if self.hyperbolic_metric_weight:
            lam = _lambda_x(ht, c)
            loss_per_dim = (lam ** 2) * loss_per_dim

        return loss_per_dim.mean()

    def _forward_abp(self, condition_repr, target_3d_repr):
        z3d = target_3d_repr.detach()
        x1 = self.target_proj(z3d)
        x0 = torch.randn_like(x1) * self.hyperbolic_noise_scale
        t = torch.rand(x1.size(0), 1, device=x1.device, dtype=x1.dtype)
        xt = (1.0 - t) * x0 + t * x1

        t_emb = self.time_mlp(t)
        c_emb = self.cond_proj(condition_repr)
        pred_v = self.velocity_net(torch.cat([xt, t_emb, c_emb], dim=1))
        true_v = x1 - xt

        return ((pred_v - true_v) ** 2).mean()

    def forward(self, condition_repr, target_3d_repr):
        if self.geometry == "euclidean":
            return self._forward_euclidean(condition_repr, target_3d_repr)
        if self.geometry == "hyperbolic":
            return self._forward_hyperbolic(condition_repr, target_3d_repr)
        if self.geometry == "abp":
            return self._forward_abp(condition_repr, target_3d_repr)
        raise ValueError(f"Unsupported FM geometry: {self.geometry}")
