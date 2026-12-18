"""Stage 3 Prior-Guided Conditional Flow Matching (CFM) acoustic decoder: Z_jepa -> PriorNet + Flow -> Mel."""

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.blocks import MultiHeadAttention, SwiGLUFeedForward


@dataclass
class FlowDecoderConfig:
    """Architecture and training hyperparameters for V4 OT-CFM FlowDecoder."""

    n_mels: int = 100
    patch_size: int = 2
    jepa_dim: int = 256
    dim: int = 512
    num_heads: int = 8
    num_layers: int = 10
    mlp_ratio: float = 4.0
    dropout: float = 0.05
    prior_dim: Optional[int] = None
    prior_layers: int = 6
    prior_dropout: float = 0.10
    sigma_min: float = 1e-4
    prior_sigma: float = 0.50
    infer_sigma: float = 0.50
    sway_s: Optional[float] = -1.0
    solver: str = "midpoint"
    spectral_loss_weight: float = 0.0
    prompt_prob: float = 0.75
    min_prompt_ratio: float = 0.15
    max_prompt_ratio: float = 0.35
    cfg_drop_prob: float = 0.12


def build_flow_time_grid(steps: int, sway_s: Optional[float] = None) -> List[float]:
    """Build monotonic [0..1] time grid (uniform when sway_s is None, else F5-TTS Sway Sampling)."""
    n = max(1, int(steps))
    if sway_s is None:
        return [float(i) / float(n) for i in range(n + 1)]
    u = torch.linspace(0.0, 1.0, n + 1, dtype=torch.float64)
    t = u + float(sway_s) * (torch.cos(0.5 * math.pi * u) - 1.0 + u)
    t = torch.clamp(t, 0.0, 1.0)
    t[0] = 0.0
    t[-1] = 1.0
    # Enforce strict monotonicity in case |sway_s| is large
    vals = t.tolist()
    for i in range(1, len(vals)):
        vals[i] = max(vals[i], min(1.0, vals[i - 1] + 1e-4 if i < len(vals) - 1 else 1.0))
    return [float(v) for v in vals]


def build_prompt_blend_mask(prompt_mask: torch.Tensor, crossfade_frames: int) -> torch.Tensor:
    """Create [B, T_mel, 1] soft blend weights ramping 1->0 at trailing edge of prompt spans."""
    blend = prompt_mask.float()
    if crossfade_frames <= 1 or not prompt_mask.any():
        return blend.unsqueeze(-1)
    bsz, t_mel = prompt_mask.shape
    for b in range(bsz):
        row = prompt_mask[b]
        if not row.any():
            continue
        # Ramp down over the last crossfade_frames of each contiguous True segment
        idx = 0
        while idx < t_mel:
            if not row[idx]:
                idx += 1
                continue
            end = idx
            while end < t_mel and row[end]:
                end += 1
            fade_len = min(crossfade_frames, end - idx)
            if fade_len > 1 and end < t_mel:
                ramp = torch.linspace(1.0, 0.0, fade_len + 2, device=blend.device, dtype=blend.dtype)[1:-1]
                blend[b, end - fade_len : end] = ramp
            idx = end
    return blend.unsqueeze(-1)


def spectral_detail_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Penalize frequency-axis smoothing, temporal jumps, and low/mid harmonic band error."""
    freq_diff = F.l1_loss(
        (pred[:, :, 1:] - pred[:, :, :-1])[mask].float(),
        (target[:, :, 1:] - target[:, :, :-1])[mask].float(),
    )
    pair_mask = mask[:, 1:] & mask[:, :-1]
    time_diff = (
        F.l1_loss(
            (pred[:, 1:, :] - pred[:, :-1, :])[pair_mask].float(),
            (target[:, 1:, :] - target[:, :-1, :])[pair_mask].float(),
        )
        if pair_mask.any()
        else freq_diff.new_tensor(0.0)
    )
    low_mid_bins = min(48, pred.size(-1))
    low_mid_l1 = F.l1_loss(
        pred[:, :, :low_mid_bins][mask].float(),
        target[:, :, :low_mid_bins][mask].float(),
    )
    return 0.5 * freq_diff + 0.25 * time_diff + 0.5 * low_mid_l1


class Conv1dResidualBlock(nn.Module):
    """Residual 1D convolution block at Mel frame rate with dropout to prevent PriorNet overfitting."""

    def __init__(self, dim: int, kernel_size: int = 5, dropout: float = 0.10) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass on [B, dim, T]."""
        h = self.conv1(x)
        h = self.norm(h.transpose(1, 2)).transpose(1, 2)
        h = self.drop(self.act(h))
        h = self.conv2(h)
        return x + h


class MelPriorNet(nn.Module):
    """Deterministic Z_jepa -> coarse Log-Mel prior predictor without ConvTranspose checkerboard artifacts."""

    def __init__(
        self,
        jepa_dim: int,
        hidden_dim: int,
        n_mels: int,
        patch_size: int,
        num_layers: int = 6,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.in_proj = nn.Linear(jepa_dim, hidden_dim)
        self.up_smooth = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=7, padding=3)
        self.blocks = nn.ModuleList(
            [Conv1dResidualBlock(hidden_dim, kernel_size=5, dropout=dropout) for _ in range(num_layers)]
        )
        self.out_norm = nn.LayerNorm(hidden_dim, eps=1e-6)
        self.out_proj = nn.Linear(hidden_dim, n_mels)

    def forward(self, z_jepa: torch.Tensor, target_frames: Optional[int] = None) -> torch.Tensor:
        """Predict coarse normalized Mel prior [B, T_mel, n_mels] from [B, N, jepa_dim]."""
        t_mel = target_frames or (z_jepa.size(1) * self.patch_size)
        h = F.silu(self.in_proj(z_jepa)).transpose(1, 2)
        if h.size(-1) != t_mel:
            h = F.interpolate(h, size=t_mel, mode="linear", align_corners=False)
        h = h + F.silu(self.up_smooth(h))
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
        """Forward pass on [B, T_mel, dim] with timestep embedding [B, dim] and strict valid_mask zeroing."""
        mask_f = valid_mask.unsqueeze(-1).to(x.dtype)
        # Local depthwise conv for silky smooth frame-to-frame spectrogram continuity without pad leakage
        conv_in = self.conv_norm(x) * mask_f
        conv_out = self.local_conv(conv_in.transpose(1, 2)).transpose(1, 2) * mask_f
        x = x + conv_out

        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.ada_lin(t_emb).unsqueeze(1).chunk(6, dim=-1)

        h1 = self.norm1(x) * (1.0 + scale_msa) + shift_msa
        x = x + gate_msa * self.attn(h1, kv_valid_mask=valid_mask)

        h2 = self.norm2(x) * (1.0 + scale_mlp) + shift_mlp
        x = x + gate_mlp * self.mlp(h2)
        return x * mask_f


class FlowDecoder(nn.Module):
    """OT-CFM v-prediction acoustic decoder conditioned on MelPriorNet, Z_jepa, and Prompt."""

    def __init__(self, cfg: FlowDecoderConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.null_jepa = nn.Parameter(torch.zeros(1, 1, cfg.jepa_dim))
        p_dim = cfg.prior_dim if cfg.prior_dim is not None else cfg.dim
        self.prior_net = MelPriorNet(
            jepa_dim=cfg.jepa_dim,
            hidden_dim=p_dim,
            n_mels=cfg.n_mels,
            patch_size=cfg.patch_size,
            num_layers=cfg.prior_layers,
            dropout=cfg.prior_dropout,
        )

        # Smoothly upsample 25Hz JEPA tokens to 100Hz Mel frames
        self.jepa_upsample_conv = nn.Sequential(
            nn.Linear(cfg.jepa_dim, cfg.dim),
            nn.SiLU(),
        )
        self.jepa_smooth = nn.Conv1d(cfg.dim, cfg.dim, kernel_size=5, padding=2)

        # Input channels: [x_t, x_t - mu_cond, mu_cond, x_prompt, prompt_mask (1), z_cond (dim)]
        in_ch = cfg.n_mels * 4 + 1 + cfg.dim
        self.in_proj = nn.Linear(in_ch, cfg.dim)
        self.time_embed = SinusoidalTimeEmbedding(embed_dim=128, out_dim=cfg.dim)
        # Inject pooled prompt mean + std spectral envelope across all AdaLN layers (exact 0 when unprompted)
        self.prompt_style_proj = nn.Linear(cfg.n_mels * 2, cfg.dim, bias=False)
        # Position-free prompt cross-attention for fine vocal timbre & breath lookup across any distance
        self.prompt_kv_proj = nn.Sequential(
            nn.Conv1d(cfg.n_mels, cfg.dim, kernel_size=5, padding=2),
            nn.SiLU(),
        )
        self.prompt_q_norm = nn.LayerNorm(cfg.dim, elementwise_affine=False, eps=1e-6)
        self.prompt_kv_norm = nn.LayerNorm(cfg.dim, elementwise_affine=False, eps=1e-6)
        self.prompt_cross_attn = MultiHeadAttention(cfg.dim, cfg.num_heads, dropout=cfg.dropout)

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
        """Predict OT-CFM velocity field dx/dt = v_theta(x_t, mu_mel, t, c) of shape [B, T_mel, n_mels]."""
        t_frames = x_t.size(1)
        z_cond = self.upsample_jepa(z_jepa, target_frames=t_frames, drop_mask=cond_drop_mask)

        # CFG drop ONLY disables z_jepa and prompt conditions; mu_mel starting prior is ALWAYS kept!
        eff_prompt_mask = prompt_mask
        eff_x_prompt = x_prompt
        if cond_drop_mask is not None and cond_drop_mask.any():
            eff_prompt_mask = prompt_mask & (~cond_drop_mask[:, None])
            eff_x_prompt = torch.where(cond_drop_mask[:, None, None], torch.zeros_like(x_prompt), x_prompt)

        pmask_f = eff_prompt_mask.unsqueeze(-1).to(x_t.dtype)
        x_res = x_t - mu_mel

        h = torch.cat([x_t, x_res, mu_mel, eff_x_prompt, pmask_f, z_cond], dim=-1)
        h = self.in_proj(h) * mel_valid_mask.unsqueeze(-1).to(x_t.dtype)

        prompt_count = pmask_f.sum(dim=1).clamp_min(1.0)
        has_prompt = (eff_prompt_mask.sum(dim=1, keepdim=True) > 0).to(x_t.dtype)
        prompt_mean = ((eff_x_prompt * pmask_f).sum(dim=1) / prompt_count) * has_prompt
        prompt_sq = (((eff_x_prompt - prompt_mean.unsqueeze(1)) ** 2) * pmask_f).sum(dim=1) / prompt_count
        prompt_std = torch.sqrt(prompt_sq + 1e-5) * has_prompt
        cond_emb = self.time_embed(t) + self.prompt_style_proj(torch.cat([prompt_mean, prompt_std], dim=-1))

        if has_prompt.any():
            p_feat = self.prompt_kv_proj(eff_x_prompt.transpose(1, 2)).transpose(1, 2)
            zero_pos = torch.zeros((x_t.size(0), t_frames), dtype=torch.long, device=x_t.device)
            cross = self.prompt_cross_attn(
                self.prompt_q_norm(h),
                x_kv=self.prompt_kv_norm(p_feat),
                pos_ids_q=zero_pos,
                pos_ids_kv=zero_pos,
                kv_valid_mask=eff_prompt_mask,
            )
            h = h + has_prompt.unsqueeze(-1) * cross * mel_valid_mask.unsqueeze(-1).to(h.dtype)

        for blk in self.blocks:
            h = blk(h, t_emb=cond_emb, valid_mask=mel_valid_mask)

        shift, scale = self.final_ada(cond_emb).unsqueeze(1).chunk(2, dim=-1)
        h = self.final_norm(h) * (1.0 + scale) + shift
        return self.out_proj(h) * mel_valid_mask.unsqueeze(-1).to(h.dtype)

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

    def compute_prior_loss(
        self,
        x1: torch.Tensor,
        z_jepa: torch.Tensor,
        mel_valid_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Train MelPriorNet cleanly with pure L1 over valid frames (no spiky diff loss)."""
        mu_mel = self.prior_net(z_jepa, target_frames=x1.size(1))
        loss = F.l1_loss(mu_mel[mel_valid_mask].float(), x1[mel_valid_mask].float())
        return loss, mu_mel

    def sample_sway_timesteps(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Sample continuous training timesteps in [0, 1] using F5-TTS Sway Sampling when sway_s is set."""
        u = torch.rand((batch_size,), device=device, dtype=torch.float32)
        if self.cfg.sway_s is not None:
            t = u + float(self.cfg.sway_s) * (torch.cos(0.5 * math.pi * u) - 1.0 + u)
            u = torch.clamp(t, 0.0, 1.0)
        return u.to(dtype=dtype)

    def compute_flow_loss(
        self,
        x1: torch.Tensor,
        z_jepa: torch.Tensor,
        mel_valid_mask: torch.Tensor,
        mu_mel: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute OT-CFM v-prediction loss (0.5*L1 + 0.5*MSE) over unprompted target frames."""
        bsz, t_mel, _ = x1.shape
        device = x1.device

        if mu_mel is None:
            with torch.no_grad():
                mu_mel = self.prior_net(z_jepa, target_frames=t_mel)
        mu_detached = mu_mel.detach()

        prompt_mask = self.sample_prompt_masks(mel_valid_mask)
        cond_drop = torch.rand((bsz,), device=device) < self.cfg.cfg_drop_prob
        eff_prompt_mask = prompt_mask & (~cond_drop[:, None])
        eff_x_prompt = torch.where(eff_prompt_mask.unsqueeze(-1), x1, torch.zeros_like(x1))

        gen_mask = mel_valid_mask & (~eff_prompt_mask)
        if not gen_mask.any():
            gen_mask = mel_valid_mask

        x0 = mu_detached + self.cfg.prior_sigma * torch.randn_like(x1)
        t = self.sample_sway_timesteps(bsz, device=device, dtype=x1.dtype)

        sigma = self.cfg.sigma_min
        t_view = t[:, None, None]
        x_t = (1.0 - (1.0 - sigma) * t_view) * x0 + t_view * x1
        x_t = torch.where(eff_prompt_mask.unsqueeze(-1), eff_x_prompt, x_t)
        target_v = x1 - (1.0 - sigma) * x0

        pred_v = self.forward(
            x_t=x_t,
            mu_mel=mu_detached,
            x_prompt=eff_x_prompt,
            prompt_mask=eff_prompt_mask,
            z_jepa=z_jepa,
            t=t,
            mel_valid_mask=mel_valid_mask,
            cond_drop_mask=cond_drop,
        )
        v_l1 = F.l1_loss(pred_v[gen_mask].float(), target_v[gen_mask].float())
        v_mse = F.mse_loss(pred_v[gen_mask].float(), target_v[gen_mask].float())
        total_loss = 0.5 * v_l1 + 0.5 * v_mse
        if self.cfg.spectral_loss_weight > 0.0:
            x1_est = x_t + (1.0 - t_view) * pred_v
            total_loss = total_loss + self.cfg.spectral_loss_weight * spectral_detail_loss(x1_est, x1, gen_mask)

        metrics = {
            "v_loss": float(total_loss.detach().item()),
            "v_l1": float(v_l1.detach().item()),
            "v_mse": float(v_mse.detach().item()),
        }
        return total_loss, metrics

    def compute_loss(
        self,
        x1: torch.Tensor,
        z_jepa: torch.Tensor,
        mel_valid_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Jointly compute PriorNet L1 + OT-CFM v-prediction loss (convenience wrapper)."""
        prior_loss, mu_mel = self.compute_prior_loss(x1, z_jepa, mel_valid_mask)
        flow_loss, f_metrics = self.compute_flow_loss(x1, z_jepa, mel_valid_mask, mu_mel=mu_mel.detach())
        total = flow_loss + prior_loss
        return total, {**f_metrics, "prior_loss": float(prior_loss.detach().item())}

    @torch.no_grad()
    def sample(
        self,
        z_jepa: torch.Tensor,
        mel_valid_mask: torch.Tensor,
        x_prompt: Optional[torch.Tensor] = None,
        prompt_mask: Optional[torch.Tensor] = None,
        steps: int = 16,
        cfg_scale: Optional[float] = None,
        seed: Optional[int] = None,
        infer_sigma: Optional[float] = None,
        sway_s: Optional[float] = None,
        solver: Optional[str] = None,
        crossfade_frames: int = 4,
        return_prior: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Generate normalized Log-Mel [B, T_mel, n_mels] using PriorNet + Sway OT-CFM ODE."""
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
        sigma = self.cfg.infer_sigma if infer_sigma is None else float(infer_sigma)
        if sigma > 0.0:
            gen = torch.Generator(device="cpu").manual_seed(seed) if seed is not None else None
            eps = torch.randn((bsz, t_mel, self.cfg.n_mels), generator=gen, dtype=z_jepa.dtype).to(device)
            x = mu_mel + sigma * eps
        else:
            x = mu_mel.clone()
        x = torch.where(prompt_mask.unsqueeze(-1), x_prompt, x)

        eff_sway = self.cfg.sway_s if sway_s is None else sway_s
        eff_solver = (solver or self.cfg.solver).lower()
        eff_cfg = 1.0 if cfg_scale is None else float(cfg_scale)
        t_grid = build_flow_time_grid(steps, sway_s=eff_sway)

        x_gen_last = x
        for step_idx in range(len(t_grid) - 1):
            t_cur = t_grid[step_idx]
            t_next = t_grid[step_idx + 1]
            dt = t_next - t_cur
            v1 = self.predict_cfg_v(x, mu_mel, x_prompt, prompt_mask, z_jepa, t_cur, mel_valid_mask, eff_cfg)
            if eff_solver == "midpoint":
                x_mid = torch.where(prompt_mask.unsqueeze(-1), x_prompt, x + 0.5 * dt * v1)
                t_mid = 0.5 * (t_cur + t_next)
                v2 = self.predict_cfg_v(x_mid, mu_mel, x_prompt, prompt_mask, z_jepa, t_mid, mel_valid_mask, eff_cfg)
                x_gen_last = x + dt * v2
            else:
                x_gen_last = x + dt * v1
            x = torch.where(prompt_mask.unsqueeze(-1), x_prompt, x_gen_last)

        if crossfade_frames > 0 and prompt_mask.any():
            blend = build_prompt_blend_mask(prompt_mask, crossfade_frames=crossfade_frames).to(x.dtype)
            x = blend * x_prompt + (1.0 - blend) * x_gen_last

        x = x * mel_valid_mask.unsqueeze(-1).to(x.dtype)
        if return_prior:
            return x, mu_mel * mel_valid_mask.unsqueeze(-1).to(mu_mel.dtype)
        return x

    def predict_cfg_v(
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
        """Compute CFG velocity field keeping mu_mel starting prior intact in unconditional pass."""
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
