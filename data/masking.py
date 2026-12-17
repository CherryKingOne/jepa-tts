"""1D multi-block contiguous masking and future prediction masking for Speech-JEPA."""

from dataclasses import dataclass
from typing import Tuple

import torch


@dataclass
class MaskConfig:
    """Parameters controlling contiguous time-block masking."""

    mask_ratio: float = 0.50
    num_infill_blocks: int = 3
    min_block_tokens: int = 5
    max_block_tokens: int = 15
    future_prob: float = 0.30
    min_future_tokens: int = 10
    max_future_tokens: int = 20
    min_context_tokens: int = 4


def sample_one_utterance_mask(
    valid_len: int,
    cfg: MaskConfig,
    generator: torch.Generator | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample context_mask and target_mask for a single utterance of length valid_len.

    Returns:
        context_mask: Bool tensor [valid_len], True where Context Encoder sees tokens.
        target_mask: Bool tensor [valid_len], True where Predictor must predict masked tokens.
    """
    target = torch.zeros(valid_len, dtype=torch.bool)
    if valid_len <= cfg.min_context_tokens + 2:
        context = torch.ones(valid_len, dtype=torch.bool)
        return context, target

    max_mask_tokens = max(1, int(valid_len * cfg.mask_ratio))
    min_ctx = min(cfg.min_context_tokens, valid_len - 1)

    # Optionally mask a contiguous suffix to train future continuation (TTS-like causality)
    use_future = bool(torch.rand(1, generator=generator).item() < cfg.future_prob)
    if use_future and valid_len > cfg.min_future_tokens + min_ctx:
        hi = min(cfg.max_future_tokens, max_mask_tokens, valid_len - min_ctx)
        lo = min(cfg.min_future_tokens, hi)
        if hi >= lo >= 1:
            flen = int(torch.randint(lo, hi + 1, (1,), generator=generator).item())
            target[valid_len - flen :] = True

    # Add multi-block contiguous infilling masks until reaching target mask_ratio budget
    max_attempts = max(cfg.num_infill_blocks * 4, 24)
    for _ in range(max_attempts):
        if int(target.sum().item()) >= max_mask_tokens:
            break
        remaining_budget = min(max_mask_tokens - int(target.sum().item()), valid_len - min_ctx - int(target.sum().item()))
        if remaining_budget < 2:
            break
        hi = min(cfg.max_block_tokens, remaining_budget, valid_len - 1)
        lo = min(cfg.min_block_tokens, hi)
        if hi < 1:
            break
        blen = int(torch.randint(max(1, lo), hi + 1, (1,), generator=generator).item())
        max_start = max(0, valid_len - blen)
        start = int(torch.randint(0, max_start + 1, (1,), generator=generator).item())
        target[start : start + blen] = True

    # Guarantee at least min_context_tokens remain visible for Context Encoder
    visible = ~target
    if int(visible.sum().item()) < min_ctx:
        need = min_ctx - int(visible.sum().item())
        masked_positions = torch.nonzero(target, as_tuple=False).squeeze(-1)
        keep_perm = torch.randperm(masked_positions.numel(), generator=generator)[:need]
        target[masked_positions[keep_perm]] = False

    context = ~target
    return context, target


def sample_batch_masks(
    valid_lengths: torch.Tensor,
    max_tokens: int,
    cfg: MaskConfig,
    generator: torch.Generator | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate padded context, target, and valid masks for a batch of utterances.

    Args:
        valid_lengths: Long tensor [B] giving valid token counts per item.
        max_tokens: Padded sequence length N across the batch.
    Returns:
        context_mask: Bool [B, N], True = visible to Context Encoder.
        target_mask: Bool [B, N], True = masked target tokens to predict.
        pad_mask: Bool [B, N], True = valid non-padding tokens.
    """
    bsz = valid_lengths.size(0)
    context_mask = torch.zeros((bsz, max_tokens), dtype=torch.bool)
    target_mask = torch.zeros((bsz, max_tokens), dtype=torch.bool)
    pad_mask = torch.zeros((bsz, max_tokens), dtype=torch.bool)

    for b in range(bsz):
        vlen = min(int(valid_lengths[b].item()), max_tokens)
        if vlen <= 0:
            continue
        pad_mask[b, :vlen] = True
        ctx, tgt = sample_one_utterance_mask(vlen, cfg, generator=generator)
        context_mask[b, :vlen] = ctx
        target_mask[b, :vlen] = tgt

    return context_mask, target_mask, pad_mask
