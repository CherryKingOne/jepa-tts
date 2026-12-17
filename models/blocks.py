"""Reusable Transformer building blocks: device selection, RMSNorm, RoPE, SwiGLU, Attention."""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def select_device() -> torch.device:
    """Select CUDA, Apple MPS, or CPU with a clear warning if CUDA driver mismatches."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.version.cuda is not None:
        print(
            f"[Warning] PyTorch was built for CUDA {torch.version.cuda}, "
            "but CUDA initialization failed (driver may be older). Falling back to next device."
        )
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * norm * self.weight


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE) supporting non-contiguous position IDs."""

    def __init__(self, head_dim: int, max_seq_len: int = 4096, base: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
        self.head_dim = head_dim
        self.base = base
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.max_seq_len = 0
        self.register_buffer("cos_cached", torch.empty(0), persistent=False)
        self.register_buffer("sin_cached", torch.empty(0), persistent=False)
        self.build_cache(max_seq_len, device=inv_freq.device)

    def build_cache(self, seq_len: int, device: torch.device) -> None:
        """Precompute cosine and sine tables up to seq_len."""
        if seq_len <= self.max_seq_len and self.cos_cached.device == device:
            return
        t = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq.to(device))
        emb = torch.cat([freqs, freqs], dim=-1)  # [seq_len, head_dim]
        self.cos_cached = emb.cos()
        self.sin_cached = emb.sin()
        self.max_seq_len = seq_len

    def forward(self, pos_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (cos, sin) of shape [B, 1, L, head_dim] for pos_ids [B, L]."""
        max_pos = int(pos_ids.max().item()) + 1 if pos_ids.numel() > 0 else 1
        if max_pos > self.max_seq_len or self.cos_cached.device != pos_ids.device:
            self.build_cache(max(max_pos, self.max_seq_len, 512), device=pos_ids.device)
        cos = self.cos_cached[pos_ids].unsqueeze(1)  # [B, 1, L, head_dim]
        sin = self.sin_cached[pos_ids].unsqueeze(1)  # [B, 1, L, head_dim]
        return cos, sin


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate the second half of the last dimension with a negative sign."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary embedding to tensor x of shape [B, H, L, head_dim]."""
    return (x * cos.to(x.dtype)) + (rotate_half(x) * sin.to(x.dtype))


class SwiGLUFeedForward(nn.Module):
    """SwiGLU feed-forward network."""

    def __init__(self, dim: int, mlp_ratio: float = 4.0, dropout: float = 0.0) -> None:
        super().__init__()
        hidden = int(dim * mlp_ratio * 2 / 3)
        hidden = max(64, ((hidden + 31) // 32) * 32)
        self.w_gate_up = nn.Linear(dim, hidden * 2, bias=False)
        self.w_down = nn.Linear(hidden, dim, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.drop(self.w_down(F.silu(gate) * up))


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention or cross-attention with optional RoPE and padding mask."""

    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.dropout = dropout
        self.rope = RotaryEmbedding(self.head_dim)

    def forward(
        self,
        x_q: torch.Tensor,
        x_kv: Optional[torch.Tensor] = None,
        pos_ids_q: Optional[torch.Tensor] = None,
        pos_ids_kv: Optional[torch.Tensor] = None,
        kv_valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute attention.

        Args:
            x_q: Query tensor [B, L_q, dim].
            x_kv: Key/Value tensor [B, L_kv, dim] (defaults to x_q for self-attention).
            pos_ids_q: Long tensor [B, L_q] for RoPE positions.
            pos_ids_kv: Long tensor [B, L_kv] for RoPE positions.
            kv_valid_mask: Bool tensor [B, L_kv], True = valid key/value token.
        """
        is_self = x_kv is None
        kv = x_q if is_self else x_kv
        bsz, l_q, _ = x_q.shape
        l_kv = kv.size(1)

        q = self.q_proj(x_q).view(bsz, l_q, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv).view(bsz, l_kv, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv).view(bsz, l_kv, self.num_heads, self.head_dim).transpose(1, 2)

        if pos_ids_q is None:
            pos_ids_q = torch.arange(l_q, device=x_q.device).unsqueeze(0).expand(bsz, l_q)
        cos_q, sin_q = self.rope(pos_ids_q)
        q = apply_rotary_emb(q, cos_q, sin_q)

        if is_self and pos_ids_kv is None:
            cos_k, sin_k = cos_q, sin_q
        else:
            if pos_ids_kv is None:
                pos_ids_kv = torch.arange(l_kv, device=kv.device).unsqueeze(0).expand(bsz, l_kv)
            cos_k, sin_k = self.rope(pos_ids_kv)
        k = apply_rotary_emb(k, cos_k, sin_k)

        attn_mask = None
        if kv_valid_mask is not None:
            # Ensure at least position 0 is valid to prevent NaN in softmax on degenerate inputs
            safe_mask = kv_valid_mask.clone()
            empty_rows = ~safe_mask.any(dim=-1)
            if empty_rows.any():
                safe_mask[empty_rows, 0] = True
            attn_mask = safe_mask[:, None, None, :]  # [B, 1, 1, L_kv]

        drop_p = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=drop_p)
        out = out.transpose(1, 2).contiguous().view(bsz, l_q, self.dim)
        return self.out_proj(out)


class TransformerBlock(nn.Module):
    """Pre-norm Transformer block with RoPE self-attention and SwiGLU MLP."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = MultiHeadAttention(dim, num_heads, dropout=dropout)
        self.norm2 = RMSNorm(dim)
        self.mlp = SwiGLUFeedForward(dim, mlp_ratio=mlp_ratio, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        pos_ids: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), pos_ids_q=pos_ids, pos_ids_kv=pos_ids, kv_valid_mask=valid_mask)
        x = x + self.mlp(self.norm2(x))
        return x
