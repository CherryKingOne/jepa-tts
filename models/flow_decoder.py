"""Stage 3 Prior-Guided Conditional Flow Matching (CFM) acoustic decoder: Z_jepa -> PriorNet + Flow -> Mel."""

from dataclasses import dataclass
import math
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.blocks import MultiHeadAttention, SwiGLUFeedForward


@dataclass
class FlowDecoderConfig:
    """Architecture and training hyperparameters for FlowDecoder."""

    n_mels: int = 100
    patch_size: int = 4
    jepa_dim: int = 256
    dim: int = 256
    num_heads: int = 4
    num_layers: int = 6
    mlp_ratio: float = 4.0
    dropout: float = 0.05
    sigma_min: float = 1e-4
    prior_sigma: float = 0.25
    prior_loss_weight: float = 1.0
    recon_loss_weight: float = 0.5
    prompt_prob: float = 0.65
    min_prompt_ratio: float = 0.15
    max_prompt_ratio: float = 0.35
    cfg_drop_prob: float = 0.10


class Conv1dResidualBlock(nn.Module):
    """Residual 1D convolution block at Mel frame rate for crisp PriorNet phonetic formants."""

    def __init__(self, dim: int, kernel_size: int = 5) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.act = nn.SiLU()
        self.conv2 = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass on [B, dim, T]."""
        h = self.conv1(x)
        h = self.norm(h.transpose(1, 2)).transpose(1, 2)
        h = self.act(h)
        h = self.conv2(h)
        return x + h


class MelPriorNet(nn.Module):
    """Deterministic Z_jepa -> coarse Log-Mel prior predictor eliminating blind noise starts."""

    def __init__(self, jepa_dim: int, hidden_dim: int, n_mels: int, patch_size: int) -> None:
        super().__init__()
        self.upsample = nn.ConvTranspose1d(jepa_dim, hidden_dim, kernel_size=patch_size, stride=patch_size)
        self.blocks = nn.ModuleList([Conv1dResidualBlock(hidden_dim, kernel_size=5) for _ in range(3)])
        self.out_norm = nn.LayerNorm(hidden_dim, eps=1e-6)
        self.out_proj = nn.Linear(hidden_dim, n_mels)

    def forward(self, z_jepa: torch.Tensor, target_frames: Optional[int] = None) -> torch.Tensor:
        """Predict coarse normalized Mel prior [B, T_mel, n_mels] from [B, N, jepa_dim]."""
        h = F.silu(self.upsample(z_jepa.transpose(1, 2)))
        if target_frames is not None and h.size(-1) != target_frames:
            h = F.interpolate(h, size=target_frames, mode="linear", align_corners=False)
        for blk in self.blocks:
            h = blk(h)
        return self.out_proj(self.out_norm(h.transpose(1, 2)))


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal embedding for continuous flow time t in [0, 1]."""

    def __init__(self, embed_dim: int = 128, out_dim: int = 256) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """Convert scalar timesteps [B] -> [B, out_dim]."""
        half = self.embed_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half)
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0) * 1000.0
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(emb.to(t.dtype))


class AdaLNZeroBlock(nn.Module):
    """Conv-augmented DiT block with AdaLN-Zero timestep conditioning and RoPE attention."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.05) -> None:
        super().__init__()
        self.local_conv = nn.Conv1d(dim, dim, kernel_size=5, padding=2, groups=dim)
        self.conv_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = MultiHeadAttention(dim, num_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = SwiGLUFeedForward(dim, mlp_ratio=mlp_ratio, dropout=dropout)

        self.ada_lin = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 6 * dim),
        )
        nn.init.zeros_(self.ada_lin[1].weight)
        nn.init.zeros_(self.ada_lin[1].bias)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        """Forward pass on [B, T_mel, dim] with timestep embedding [B, dim]."""
        # Local depthwise conv for silky smooth frame-to-frame spectrogram continuity
        conv_in = self.conv_norm(x) * valid_mask.unsqueeze(-1).to(x.dtype)
        x = x + self.local_conv(conv_in.transpose(1, 2)).transpose(1, 2)

        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.ada_lin(t_emb).unsqueeze(1).chunk(6, dim=-1)

        h1 = self.norm1(x) * (1.0 + scale_msa) + shift_msa
        x = x + gate_msa * self.attn(h1, kv_valid_mask=valid_mask)

        h2 = self.norm2(x) * (1.0 + scale_mlp) + shift_mlp
        x = x + gate_mlp * self.mlp(h2)
        return x


class FlowDecoder(nn.Module):
    """Conditional Flow Matching acoustic decoder mapping Z_jepa (+ optional acoustic prompt) to Mel."""

    def __init__(self, cfg: FlowDecoderConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.null_jepa = nn.Parameter(torch.zeros(1, 1, cfg.jepa_dim))
        self.prior_net = MelPriorNet(cfg.jepa_dim, cfg.dim, cfg.n_mels, cfg.patch_size)

        # Smoothly upsample 25Hz JEPA tokens to 100Hz Mel frames
        self.jepa_upsample_conv = nn.Sequential(
            nn.Linear(cfg.jepa_dim, cfg.dim),
            nn.SiLU(),
        )
        self.jepa_smooth = nn.Conv1d(cfg.dim, cfg.dim, kernel_size=5, padding=2)

        # Input channels: [x_t (n_mels), mu_cond (n_mels), x_prompt (n_mels), prompt_mask (1), z_cond (dim)]
        in_ch = cfg.n_mels * 3 + 1 + cfg.dim
        self.in_proj = nn.Linear(in_ch, cfg.dim)
        self.time_embed = SinusoidalTimeEmbedding(embed_dim=128, out_dim=cfg.dim)
        # Inject pooled prompt spectral envelope across all AdaLN layers (exact 0 when unprompted)
        self.prompt_style_proj = nn.Linear(cfg.n_mels, cfg.dim, bias=False)

        self.blocks = nn.ModuleList(
            [
                AdaLNZeroBlock(dim=cfg.dim, num_heads=cfg.num_heads, mlp_ratio=cfg.mlp_ratio, dropout=cfg.dropout)
                for _ in range(cfg.num_layers)
            ]
        )

        self.final_norm = nn.LayerNorm(cfg.dim, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(cfg.dim, 2 * cfg.dim))
        nn.init.zeros_(self.final_ada[1].weight)
        nn.init.zeros_(self.final_ada[1].bias)
        self.out_proj = nn.Linear(cfg.dim, cfg.n_mels)

    def upsample_jepa(self, z_jepa: torch.Tensor, target_frames: int, drop_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Upsample [B, N, jepa_dim] to [B, target_frames, dim], applying optional CFG drop."""
        if drop_mask is not None and drop_mask.any():
            null = self.null_jepa.expand(z_jepa.size(0), z_jepa.size(1), -1).to(z_jepa.dtype)
            z_jepa = torch.where(drop_mask[:, None, None], null, z_jepa)

        z = self.jepa_upsample_conv(z_jepa)  # [B, N, dim]
        z = F.interpolate(z.transpose(1, 2), size=target_frames, mode="linear", align_corners=False)
        z = z + F.silu(self.jepa_smooth(z))
        return z.transpose(1, 2)  # [B, T_mel, dim]

    def forward(
        self,
        x_t: torch.Tensor,
        mu_mel: torch.Tensor,
        x_prompt: torch.Tensor,
        prompt_mask: torch.Tensor,
        z_jepa: torch.Tensor,
        t: torch.Tensor,
        mel_valid_mask: torch.Tensor,
        cond_drop_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict velocity field dx/dt of shape [B, T_mel, n_mels]."""
        t_frames = x_t.size(1)
        z_cond = self.upsample_jepa(z_jepa, target_frames=t_frames, drop_mask=cond_drop_mask)
        mu_cond = mu_mel
        if cond_drop_mask is not None and cond_drop_mask.any():
            mu_cond = torch.where(cond_drop_mask[:, None, None], torch.zeros_like(mu_mel), mu_mel)
        pmask_f = prompt_mask.unsqueeze(-1).to(x_t.dtype)

        h = torch.cat([x_t, mu_cond, x_prompt, pmask_f, z_cond], dim=-1)
        h = self.in_proj(h)

        prompt_count = pmask_f.sum(dim=1).clamp_min(1.0)
        has_prompt = (prompt_mask.sum(dim=1, keepdim=True) > 0).to(x_t.dtype)
        prompt_mean = ((x_prompt * pmask_f).sum(dim=1) / prompt_count) * has_prompt
        cond_emb = self.time_embed(t) + self.prompt_style_proj(prompt_mean)

        for blk in self.blocks:
            h = blk(h, t_emb=cond_emb, valid_mask=mel_valid_mask)

        shift, scale = self.final_ada(cond_emb).unsqueeze(1).chunk(2, dim=-1)
        h = self.final_norm(h) * (1.0 + scale) + shift
        return self.out_proj(h)

    def sample_prompt_masks(self, mel_valid_mask: torch.Tensor) -> torch.Tensor:
        """Randomly sample in-context acoustic prompt spans during training."""
        bsz, max_t = mel_valid_mask.shape
        prompt_mask = torch.zeros((bsz, max_t), dtype=torch.bool, device=mel_valid_mask.device)
        valid_lens = mel_valid_mask.sum(dim=1)

        for b in range(bsz):
            vlen = int(valid_lens[b].item())
            if vlen < 40 or torch.rand(1, device=mel_valid_mask.device).item() > self.cfg.prompt_prob:
                continue
            ratio = self.cfg.min_prompt_ratio + torch.rand(1, device=mel_valid_mask.device).item() * (
                self.cfg.max_prompt_ratio - self.cfg.min_prompt_ratio
            )
            plen = max(12, min(vlen - 16, int(vlen * ratio)))
            # Half the time keep prefix prompt (standard continuation), half random interior span
            if torch.rand(1, device=mel_valid_mask.device).item() < 0.5:
                start = 0
            else:
                start = int(torch.randint(0, max(1, vlen - plen + 1), (1,), device=mel_valid_mask.device).item())
            prompt_mask[b, start : start + plen] = True
        return prompt_mask

    def compute_loss(
        self,
        x1: torch.Tensor,
        z_jepa: torch.Tensor,
        mel_valid_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute PriorNet L1 + Prior-Guided CFM velocity MSE losses."""
        bsz, t_mel, _ = x1.shape
        device = x1.device

        mu_mel = self.prior_net(z_jepa, target_frames=t_mel)
        prior_loss = F.l1_loss(mu_mel[mel_valid_mask].float(), x1[mel_valid_mask].float())

        prompt_mask = self.sample_prompt_masks(mel_valid_mask)
        gen_mask = mel_valid_mask & (~prompt_mask)
        if not gen_mask.any():
            gen_mask = mel_valid_mask

        mu_detached = mu_mel.detach()
        x_prompt = torch.where(prompt_mask.unsqueeze(-1), x1, torch.zeros_like(x1))
        x0 = mu_detached + self.cfg.prior_sigma * torch.randn_like(x1)
        t = torch.rand((bsz,), device=device, dtype=x1.dtype)

        sigma = self.cfg.sigma_min
        t_view = t[:, None, None]
        x_t = (1.0 - (1.0 - sigma) * t_view) * x0 + t_view * x1
        x_t = torch.where(prompt_mask.unsqueeze(-1), x1, x_t)
        target_v = x1 - (1.0 - sigma) * x0

        cond_drop = torch.rand((bsz,), device=device) < self.cfg.cfg_drop_prob
        pred_v = self.forward(
            x_t=x_t,
            mu_mel=mu_detached,
            x_prompt=x_prompt,
            prompt_mask=prompt_mask,
            z_jepa=z_jepa,
            t=t,
            mel_valid_mask=mel_valid_mask,
            cond_drop_mask=cond_drop,
        )
        cfm_loss = F.mse_loss(pred_v[gen_mask].float(), target_v[gen_mask].float())
        x1_hat = x_t + (1.0 - t_view) * pred_v
        recon_loss = F.l1_loss(x1_hat[gen_mask].float(), x1[gen_mask].float())
        total_loss = (
            cfm_loss
            + self.cfg.prior_loss_weight * prior_loss
            + self.cfg.recon_loss_weight * recon_loss
        )
        metrics = {
            "cfm_loss": float(cfm_loss.detach().item()),
            "prior_loss": float(prior_loss.detach().item()),
            "recon_loss": float(recon_loss.detach().item()),
        }
        return total_loss, metrics

    @torch.no_grad()
    def sample(
        self,
        z_jepa: torch.Tensor,
        mel_valid_mask: torch.Tensor,
        x_prompt: Optional[torch.Tensor] = None,
        prompt_mask: Optional[torch.Tensor] = None,
        steps: int = 16,
        cfg_scale: float = 1.8,
        seed: Optional[int] = None,
        return_prior: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Generate normalized Log-Mel [B, T_mel, n_mels] using PriorNet + 2nd-order Midpoint ODE."""
        bsz, n_tok, _ = z_jepa.shape
        t_mel = n_tok * self.cfg.patch_size
        device = z_jepa.device

        if prompt_mask is None:
            prompt_mask = torch.zeros((bsz, t_mel), dtype=torch.bool, device=device)
        if x_prompt is None:
            x_prompt = torch.zeros((bsz, t_mel, self.cfg.n_mels), dtype=z_jepa.dtype, device=device)
        else:
            x_prompt = torch.where(prompt_mask.unsqueeze(-1), x_prompt, torch.zeros_like(x_prompt))

        mu_mel = self.prior_net(z_jepa, target_frames=t_mel)
        gen = torch.Generator(device="cpu").manual_seed(seed) if seed is not None else None
        eps = torch.randn((bsz, t_mel, self.cfg.n_mels), generator=gen, dtype=z_jepa.dtype).to(device)
        x = mu_mel + self.cfg.prior_sigma * eps
        x = torch.where(prompt_mask.unsqueeze(-1), x_prompt, x)

        dt = 1.0 / float(max(1, steps))
        for step_idx in range(steps):
            t_cur = float(step_idx) * dt
            v1 = self.predict_cfg_velocity(x, mu_mel, x_prompt, prompt_mask, z_jepa, t_cur, mel_valid_mask, cfg_scale)
            x_mid = x + 0.5 * dt * v1
            x_mid = torch.where(prompt_mask.unsqueeze(-1), x_prompt, x_mid)
            v2 = self.predict_cfg_velocity(x_mid, mu_mel, x_prompt, prompt_mask, z_jepa, t_cur + 0.5 * dt, mel_valid_mask, cfg_scale)
            x = x + dt * v2
            x = torch.where(prompt_mask.unsqueeze(-1), x_prompt, x)

        if return_prior:
            return x, mu_mel
        return x

    def predict_cfg_velocity(
        self,
        x: torch.Tensor,
        mu_mel: torch.Tensor,
        x_prompt: torch.Tensor,
        prompt_mask: torch.Tensor,
        z_jepa: torch.Tensor,
        t_scalar: float,
        mel_valid_mask: torch.Tensor,
        cfg_scale: float,
    ) -> torch.Tensor:
        """Compute CFG velocity with batched conditional/unconditional pass when cfg_scale != 1.0."""
        bsz = x.size(0)
        t = torch.full((bsz,), t_scalar, device=x.device, dtype=x.dtype)
        if abs(cfg_scale - 1.0) < 1e-4:
            return self.forward(x, mu_mel, x_prompt, prompt_mask, z_jepa, t, mel_valid_mask)

        x_cat = torch.cat([x, x], dim=0)
        mu_cat = torch.cat([mu_mel, mu_mel], dim=0)
        xp_cat = torch.cat([x_prompt, x_prompt], dim=0)
        pm_cat = torch.cat([prompt_mask, prompt_mask], dim=0)
        zj_cat = torch.cat([z_jepa, z_jepa], dim=0)
        t_cat = torch.cat([t, t], dim=0)
        vm_cat = torch.cat([mel_valid_mask, mel_valid_mask], dim=0)
        drop_cat = torch.cat(
            [torch.zeros(bsz, dtype=torch.bool, device=x.device), torch.ones(bsz, dtype=torch.bool, device=x.device)],
            dim=0,
        )
        v_cond, v_uncond = self.forward(x_cat, mu_cat, xp_cat, pm_cat, zj_cat, t_cat, vm_cat, drop_cat).chunk(2, dim=0)
        return v_uncond + cfg_scale * (v_cond - v_uncond)
