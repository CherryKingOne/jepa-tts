"""Stage 1 Speech-JEPA: 1D PatchEmbed, EMA Target Encoder, Context Encoder, and Predictor."""

import copy
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.blocks import RMSNorm, TransformerBlock


@dataclass
class SpeechJEPAConfig:
    """Architecture hyperparameters for Speech-JEPA."""

    n_mels: int = 100
    patch_size: int = 2
    dim: int = 256
    num_heads: int = 4
    encoder_layers: int = 6
    predictor_dim: int = 192
    predictor_heads: int = 4
    predictor_layers: int = 4
    mlp_ratio: float = 4.0
    dropout: float = 0.05
    target_last_k_layers: int = 3


class PatchEmbed1D(nn.Module):
    """Slice Log-Mel spectrogram [B, T_mel, n_mels] along time into 1D tokens [B, N, dim]."""

    def __init__(self, n_mels: int, dim: int, patch_size: int) -> None:
        super().__init__()
        self.patch_size = patch_size
        # Stride == kernel_size prevents leakage across masked 40ms boundaries
        self.proj = nn.Conv1d(n_mels, dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(dim)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        # [B, T_mel, n_mels] -> [B, n_mels, T_mel] -> [B, dim, N] -> [B, N, dim]
        x = self.proj(mel.transpose(1, 2)).transpose(1, 2)
        return self.norm(x)


class AudioEncoder(nn.Module):
    """Transformer backbone operating on 1D speech tokens with RoPE."""

    def __init__(
        self,
        n_mels: int,
        patch_size: int,
        dim: int,
        num_heads: int,
        num_layers: int,
        mlp_ratio: float,
        dropout: float,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.patch_embed = PatchEmbed1D(n_mels=n_mels, dim=dim, patch_size=patch_size)
        self.blocks = nn.ModuleList(
            [TransformerBlock(dim=dim, num_heads=num_heads, mlp_ratio=mlp_ratio, dropout=dropout) for _ in range(num_layers)]
        )
        # Parameter-free final norm prevents gaming VICReg variance via affine scale inflation
        self.final_norm = nn.LayerNorm(dim, elementwise_affine=False)

    def encode_tokens(
        self,
        x_tokens: torch.Tensor,
        pos_ids: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
        return_all_layers: bool = False,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Run Transformer blocks over pre-embedded tokens [B, L, dim]."""
        layer_outputs: List[torch.Tensor] = []
        x = x_tokens
        for blk in self.blocks:
            x = blk(x, pos_ids=pos_ids, valid_mask=valid_mask)
            if return_all_layers:
                layer_outputs.append(x)
        x = self.final_norm(x)
        return x, layer_outputs

    def forward(
        self,
        mel: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        return_all_layers: bool = False,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Embed full Mel spectrogram and encode all tokens."""
        x_tokens = self.patch_embed(mel)  # [B, N, dim]
        bsz, n_tok, _ = x_tokens.shape
        pos_ids = torch.arange(n_tok, device=x_tokens.device).unsqueeze(0).expand(bsz, n_tok)
        return self.encode_tokens(x_tokens, pos_ids=pos_ids, valid_mask=valid_mask, return_all_layers=return_all_layers)


class LatentPredictor(nn.Module):
    """Predict target latent representations at masked positions from visible context."""

    def __init__(
        self,
        encoder_dim: int,
        predictor_dim: int,
        num_heads: int,
        num_layers: int,
        mlp_ratio: float,
        dropout: float,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(encoder_dim, predictor_dim)
        self.mask_token = nn.Parameter(torch.randn(1, 1, predictor_dim) * 0.02)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(dim=predictor_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, dropout=dropout)
                for _ in range(num_layers)
            ]
        )
        self.norm = RMSNorm(predictor_dim)
        self.out_proj = nn.Linear(predictor_dim, encoder_dim)

    def forward(
        self,
        h_ctx: torch.Tensor,
        ctx_pos_ids: torch.Tensor,
        ctx_valid_mask: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Scatter visible context features into full sequence canvas and predict [MASK] targets.

        Args:
            h_ctx: Context Encoder outputs [B, L_ctx_max, encoder_dim].
            ctx_pos_ids: Original time indices of visible tokens [B, L_ctx_max].
            ctx_valid_mask: Bool [B, L_ctx_max], True = real visible token (not batch pad).
            pad_mask: Bool [B, N], True = valid non-padding positions in full utterance.
        Returns:
            Predicted full-sequence features of shape [B, N, encoder_dim].
        """
        bsz, n_full = pad_mask.shape
        h_proj = self.in_proj(h_ctx)  # [B, L_ctx_max, pred_dim]
        canvas = self.mask_token.expand(bsz, n_full, -1).clone()

        for b in range(bsz):
            keep = ctx_valid_mask[b]
            if keep.any():
                pos_b = ctx_pos_ids[b, keep]
                canvas[b, pos_b] = h_proj[b, keep]

        full_pos_ids = torch.arange(n_full, device=canvas.device).unsqueeze(0).expand(bsz, n_full)
        x = canvas
        for blk in self.blocks:
            x = blk(x, pos_ids=full_pos_ids, valid_mask=pad_mask)
        return self.out_proj(self.norm(x))  # [B, N, encoder_dim]


def pack_visible_tokens(
    x_tokens: torch.Tensor,
    keep_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Drop masked tokens cleanly so Context Encoder only computes over visible tokens.

    Args:
        x_tokens: Embedded tokens [B, N, dim].
        keep_mask: Bool [B, N], True = keep for Context Encoder.
    Returns:
        x_packed: [B, L_ctx_max, dim]
        pos_ids: [B, L_ctx_max]
        valid_mask: Bool [B, L_ctx_max]
    """
    bsz, _, dim = x_tokens.shape
    device = x_tokens.device
    indices_list = [torch.nonzero(keep_mask[b], as_tuple=False).squeeze(-1) for b in range(bsz)]
    max_len = max(1, max(idx.numel() for idx in indices_list))

    x_packed = torch.zeros((bsz, max_len, dim), device=device, dtype=x_tokens.dtype)
    pos_ids = torch.zeros((bsz, max_len), device=device, dtype=torch.long)
    valid_mask = torch.zeros((bsz, max_len), device=device, dtype=torch.bool)

    for b, idx in enumerate(indices_list):
        k = idx.numel()
        if k > 0:
            x_packed[b, :k] = x_tokens[b, idx]
            pos_ids[b, :k] = idx
            valid_mask[b, :k] = True

    return x_packed, pos_ids, valid_mask


class SpeechJEPA(nn.Module):
    """Joint-Embedding Predictive Architecture for self-supervised speech representation."""

    def __init__(self, cfg: SpeechJEPAConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.context_encoder = AudioEncoder(
            n_mels=cfg.n_mels,
            patch_size=cfg.patch_size,
            dim=cfg.dim,
            num_heads=cfg.num_heads,
            num_layers=cfg.encoder_layers,
            mlp_ratio=cfg.mlp_ratio,
            dropout=cfg.dropout,
        )
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)
        self.target_encoder.eval()

        self.predictor = LatentPredictor(
            encoder_dim=cfg.dim,
            predictor_dim=cfg.predictor_dim,
            num_heads=cfg.predictor_heads,
            num_layers=cfg.predictor_layers,
            mlp_ratio=cfg.mlp_ratio,
            dropout=cfg.dropout,
        )

    @torch.no_grad()
    def extract_target_latents(self, mel: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        """Compute averaged normalized last-K-layer features from EMA Target Encoder.

        Returns:
            Tensor [B, N, dim] representing semantic + prosodic speech targets.
        """
        self.target_encoder.eval()
        final_out, layers = self.target_encoder(mel, valid_mask=pad_mask, return_all_layers=True)
        k = min(self.cfg.target_last_k_layers, len(layers))
        if k <= 0:
            return F.layer_norm(final_out, (self.cfg.dim,))
        selected = [F.layer_norm(h, (self.cfg.dim,)) for h in layers[-k:]]
        avg = torch.stack(selected, dim=0).mean(dim=0)
        return F.layer_norm(avg, (self.cfg.dim,))

    @torch.no_grad()
    def update_target_encoder(self, momentum: float) -> None:
        """Update Target Encoder weights as EMA of Context Encoder."""
        for p_tgt, p_ctx in zip(self.target_encoder.parameters(), self.context_encoder.parameters()):
            p_tgt.data.mul_(momentum).add_(p_ctx.data, alpha=1.0 - momentum)

    def forward(
        self,
        mel: torch.Tensor,
        context_mask: torch.Tensor,
        target_mask: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass for Stage 1 training.

        Args:
            mel: [B, T_mel, n_mels]
            context_mask: Bool [B, N], visible tokens for Context Encoder
            target_mask: Bool [B, N], masked tokens to predict
            pad_mask: Bool [B, N], valid non-padding tokens
        """
        # 1. Target branch (Teacher sees full audio, stop-grad)
        z_target_all = self.extract_target_latents(mel, pad_mask=pad_mask)  # [B, N, dim]

        # 2. Context branch (Student drops masked tokens completely)
        x_tokens = self.context_encoder.patch_embed(mel)  # [B, N, dim]
        keep_mask = context_mask & pad_mask
        x_ctx, ctx_pos_ids, ctx_valid_mask = pack_visible_tokens(x_tokens, keep_mask)
        h_ctx, _ = self.context_encoder.encode_tokens(
            x_ctx, pos_ids=ctx_pos_ids, valid_mask=ctx_valid_mask, return_all_layers=False
        )  # [B, L_ctx_max, dim]

        # 3. Predictor branch
        z_pred_all = self.predictor(h_ctx, ctx_pos_ids, ctx_valid_mask, pad_mask)  # [B, N, dim]

        # 4. Slice masked target positions and valid student representations
        predict_mask = target_mask & pad_mask
        z_pred = z_pred_all[predict_mask]       # [M_tgt, dim]
        z_target = z_target_all[predict_mask]   # [M_tgt, dim]
        h_ctx_valid = h_ctx[ctx_valid_mask]     # [M_ctx, dim]
        z_ctx_pred = z_pred_all[keep_mask]      # [M_ctx, dim] aligned 1:1 with h_ctx_valid

        return {
            "z_pred": z_pred,
            "z_target": z_target,
            "h_ctx_valid": h_ctx_valid,
            "z_ctx_pred": z_ctx_pred,
            "z_target_valid": z_target_all[pad_mask],
        }
