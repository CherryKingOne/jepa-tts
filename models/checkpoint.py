"""Safe model checkpoint serialization using .safetensors (tensors + JSON metadata)."""

import json
from pathlib import Path
from typing import Any, Dict, Tuple

from safetensors import safe_open
from safetensors.torch import save_file
import torch


def ensure_safetensors_path(path: str | Path) -> Path:
    """Ensure checkpoint path uses the .safetensors extension."""
    p = Path(path)
    if p.suffix != ".safetensors":
        p = p.with_suffix(".safetensors")
    return p


def save_checkpoint(
    path: str | Path,
    state_dict: Dict[str, torch.Tensor],
    metadata: Dict[str, Any],
) -> Path:
    """Save model state_dict and JSON-serializable metadata into a single .safetensors file."""
    out_path = ensure_safetensors_path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    contiguous_tensors = {k: v.detach().cpu().contiguous() for k, v in state_dict.items()}
    encoded_meta = {k: json.dumps(v, ensure_ascii=False) for k, v in metadata.items()}
    save_file(contiguous_tensors, str(out_path), metadata=encoded_meta)
    return out_path


def load_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Load tensors and parsed metadata from a .safetensors checkpoint file."""
    ckpt_path = Path(path)
    tensors: Dict[str, torch.Tensor] = {}
    parsed_meta: Dict[str, Any] = {}
    with safe_open(str(ckpt_path), framework="pt", device=str(device)) as f:
        raw_meta = f.metadata() or {}
        for k, v in raw_meta.items():
            try:
                parsed_meta[k] = json.loads(v)
            except json.JSONDecodeError:
                parsed_meta[k] = v
        for key in f.keys():
            tensors[key] = f.get_tensor(key)
    return tensors, parsed_meta
