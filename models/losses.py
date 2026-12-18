"""Stage 1 losses: latent prediction loss, VICReg, and SADL (Supply-Demand) anti-collapse."""

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn.functional as F


@dataclass
class JEPALossConfig:
    """Loss weighting hyperparameters."""

    beta: float = 1.0
    var_weight: float = 1.5
    cov_weight: float = 0.02
    std_target: float = 0.9
    sadl_weight: float = 0.5


def excitation_score(z: torch.Tensor, shrink: float = 0.05, eps: float = 1e-5) -> torch.Tensor:
    """Compute centered, trace-normalized log-determinant excitation F_exc in (0, 1]."""
    xc = z - z.mean(dim=0, keepdim=True)
    dim = xc.size(1)
    cov = (xc.T @ xc) / float(max(1, xc.size(0) - 1))
    scale = cov.trace().clamp_min(eps) / float(dim)
    c_norm = cov / scale
    eye = torch.eye(dim, dtype=c_norm.dtype, device=c_norm.device)
    c_reg = (1.0 - shrink) * c_norm + shrink * eye
    _, logdet = torch.linalg.slogdet(c_reg)
    return torch.exp(logdet / float(dim)).clamp(min=eps, max=1.0)


def transmission_score(
    h_enc: torch.Tensor,
    z_proj_sg: torch.Tensor,
    reg: float = 0.05,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Compute regularized CCA transmission score F_tr in [0, 1] from encoder H to detached Z."""
    hc = h_enc - h_enc.mean(dim=0, keepdim=True)
    zc = z_proj_sg - z_proj_sg.mean(dim=0, keepdim=True)
    dim = hc.size(1)
    denom = float(max(1, hc.size(0) - 1))
    eye = torch.eye(dim, dtype=hc.dtype, device=hc.device)
    # Normalize per-axis variance so scale cannot distort canonical correlation
    hc = hc / torch.sqrt(hc.var(dim=0, unbiased=False) + eps)
    zc = zc / torch.sqrt(zc.var(dim=0, unbiased=False) + eps)
    chh = (hc.T @ hc) / denom + reg * eye
    czz = (zc.T @ zc) / denom + reg * eye
    chz = (hc.T @ zc) / denom
    a = torch.linalg.solve(chh, chz)
    b = torch.linalg.solve(czz, chz.T)
    return ((a * b.T).sum() / float(dim)).clamp(min=eps, max=1.0)


def sadl_anti_collapse_loss(
    h_enc: torch.Tensor,
    z_proj: torch.Tensor,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One-sided Supply-Demand loss (SADL, arXiv:2611.21596) between encoder H and predictor Z."""
    if h_enc.size(0) < 4 or h_enc.size(0) != z_proj.size(0):
        zero = h_enc.sum() * 0.0
        return zero, zero, zero

    h_f = h_enc.float()
    z_sg = z_proj.detach().float()
    with torch.no_grad():
        q_demand = excitation_score(z_sg, eps=eps)
    k_exc = excitation_score(h_f, eps=eps)
    k_tr = transmission_score(h_f, z_sg, eps=eps)
    k_supply = torch.minimum(k_exc, k_tr)

    deficit = F.relu(torch.log(q_demand + eps) - torch.log(k_supply + eps))
    return deficit.pow(2), k_supply, q_demand


def vicreg_anti_collapse_loss(
    z: torch.Tensor,
    std_target: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute variance hinge loss and off-diagonal covariance decorrelation loss.

    Args:
        z: Flattened valid embeddings of shape [M, D].
    Returns:
        (var_loss, cov_loss, mean_channel_std)
    """
    if z.size(0) < 2:
        zero = z.sum() * 0.0
        return zero, zero, zero

    z = z.float()
    std = torch.sqrt(z.var(dim=0, unbiased=False) + 1e-4)  # [D]
    var_loss = F.relu(std_target - std).mean()

    z_centered = z - z.mean(dim=0, keepdim=True)
    cov = (z_centered.T @ z_centered) / float(z.size(0) - 1)  # [D, D]
    dim = cov.size(0)
    off_diag_mask = ~torch.eye(dim, dtype=torch.bool, device=cov.device)
    cov_loss = (cov[off_diag_mask] ** 2).sum() / float(dim)

    return var_loss, cov_loss, std.mean()


def compute_jepa_loss(
    outputs: Dict[str, torch.Tensor],
    cfg: JEPALossConfig,
) -> tuple[torch.Tensor, Dict[str, float]]:
    """Compute total Speech-JEPA loss and diagnostic metrics."""
    z_pred = outputs["z_pred"].float()
    z_target = outputs["z_target"].detach().float()
    h_ctx_valid = outputs["h_ctx_valid"].float()

    if z_pred.numel() == 0:
        zero = h_ctx_valid.sum() * 0.0
        return zero, {
            "total": 0.0,
            "pred": 0.0,
            "var": 0.0,
            "cov": 0.0,
            "sadl": 0.0,
            "ctx_std": 0.0,
            "tgt_std": 0.0,
            "cos": 0.0,
        }

    pred_loss = F.smooth_l1_loss(z_pred, z_target, beta=cfg.beta)
    var_loss, cov_loss, ctx_std = vicreg_anti_collapse_loss(h_ctx_valid, std_target=cfg.std_target)
    z_ctx_pred = outputs.get("z_ctx_pred")
    if z_ctx_pred is not None and cfg.sadl_weight > 0.0:
        sadl_loss, k_sup, q_dem = sadl_anti_collapse_loss(h_ctx_valid, z_ctx_pred)
    else:
        sadl_loss = h_ctx_valid.sum() * 0.0

    total_loss = (
        pred_loss
        + cfg.var_weight * var_loss
        + cfg.cov_weight * cov_loss
        + cfg.sadl_weight * sadl_loss
    )

    with torch.no_grad():
        cos_sim = F.cosine_similarity(z_pred, z_target, dim=-1).mean().item()
        tgt_valid = outputs["z_target_valid"]
        tgt_std = torch.sqrt(tgt_valid.var(dim=0, unbiased=False) + 1e-4).mean().item() if tgt_valid.size(0) > 1 else 0.0

    metrics = {
        "total": float(total_loss.item()),
        "pred": float(pred_loss.item()),
        "var": float(var_loss.item()),
        "cov": float(cov_loss.item()),
        "sadl": float(sadl_loss.item()),
        "ctx_std": float(ctx_std.item()),
        "tgt_std": float(tgt_std),
        "cos": float(cos_sim),
    }
    return total_loss, metrics
