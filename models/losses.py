"""Stage 1 losses: latent prediction loss + VICReg variance-covariance anti-collapse regularization."""

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn.functional as F


@dataclass
class JEPALossConfig:
    """Loss weighting hyperparameters."""

    beta: float = 1.0
    var_weight: float = 0.15
    cov_weight: float = 0.02
    std_target: float = 1.0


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
        return zero, {"total": 0.0, "pred": 0.0, "var": 0.0, "cov": 0.0, "ctx_std": 0.0, "tgt_std": 0.0, "cos": 0.0}

    pred_loss = F.smooth_l1_loss(z_pred, z_target, beta=cfg.beta)
    var_loss, cov_loss, ctx_std = vicreg_anti_collapse_loss(h_ctx_valid, std_target=cfg.std_target)
    total_loss = pred_loss + cfg.var_weight * var_loss + cfg.cov_weight * cov_loss

    with torch.no_grad():
        cos_sim = F.cosine_similarity(z_pred, z_target, dim=-1).mean().item()
        tgt_valid = outputs["z_target_valid"]
        tgt_std = torch.sqrt(tgt_valid.var(dim=0, unbiased=False) + 1e-4).mean().item() if tgt_valid.size(0) > 1 else 0.0

    metrics = {
        "total": float(total_loss.item()),
        "pred": float(pred_loss.item()),
        "var": float(var_loss.item()),
        "cov": float(cov_loss.item()),
        "ctx_std": float(ctx_std.item()),
        "tgt_std": float(tgt_std),
        "cos": float(cos_sim),
    }
    return total_loss, metrics
