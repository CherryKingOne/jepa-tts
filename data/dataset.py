"""PyTorch Dataset and batch collation for Stage 1 (Speech-JEPA) and multilingual sampling."""

import json
from pathlib import Path
import random
from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import Dataset, Sampler

from data.audio_frontend import AudioConfig, AudioFrontend
from data.masking import MaskConfig, sample_batch_masks


def load_manifest(manifest_path: str | Path) -> List[Dict[str, Any]]:
    """Read manifest.jsonl lines into a list of sample dictionaries."""
    records: List[Dict[str, Any]] = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


class Stage1AudioDataset(Dataset):
    """Pure-audio dataset returning normalized Log-Mel spectrograms for Speech-JEPA."""

    def __init__(
        self,
        manifest_path: str | Path,
        data_root: str | Path,
        audio_cfg: AudioConfig,
        mel_mean: float = 0.0,
        mel_std: float = 1.0,
        max_duration_sec: Optional[float] = None,
        records: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        self.records = list(records) if records is not None else load_manifest(manifest_path)
        self.data_root = Path(data_root)
        self.audio_cfg = audio_cfg
        self.frontend = AudioFrontend(audio_cfg, mel_mean=mel_mean, mel_std=mel_std)
        self.max_frames = (
            int(max_duration_sec * audio_cfg.sample_rate / audio_cfg.hop_length)
            if max_duration_sec is not None
            else None
        )
        if self.max_frames is not None:
            self.max_frames = (self.max_frames // audio_cfg.patch_size) * audio_cfg.patch_size

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        audio_path = self.data_root / rec["audio"]
        _, mel = self.frontend.extract_from_file(audio_path, apply_norm=True)

        # Random crop for ultra-long utterances to keep batch memory bounded
        if self.max_frames is not None and mel.size(0) > self.max_frames:
            max_start_tok = (mel.size(0) - self.max_frames) // self.audio_cfg.patch_size
            start_tok = random.randint(0, max_start_tok)
            start_f = start_tok * self.audio_cfg.patch_size
            mel = mel[start_f : start_f + self.max_frames]

        n_tokens = mel.size(0) // self.audio_cfg.patch_size
        return {
            "id": rec["id"],
            "language": rec.get("language", "zh"),
            "mel": mel,            # [T_mel, n_mels]
            "n_tokens": n_tokens,  # int
        }


class LanguageTemperatureSampler(Sampler[int]):
    """Sample indices across languages with probability proportional to count^alpha."""

    def __init__(
        self,
        records: List[Dict[str, Any]],
        alpha: float = 0.6,
        num_samples: Optional[int] = None,
        seed: int = 42,
    ) -> None:
        self.records = records
        self.num_samples = num_samples or len(records)
        self.rng = random.Random(seed)

        lang_counts: Dict[str, int] = {}
        for r in records:
            lg = r.get("language", "zh")
            lang_counts[lg] = lang_counts.get(lg, 0) + 1

        lang_weights = {lg: (cnt ** alpha) / cnt for lg, cnt in lang_counts.items()}
        self.weights = [lang_weights[r.get("language", "zh")] for r in records]

    def __iter__(self):
        indices = list(range(len(self.records)))
        chosen = self.rng.choices(indices, weights=self.weights, k=self.num_samples)
        return iter(chosen)

    def __len__(self) -> int:
        return self.num_samples


def collate_stage1(
    batch: List[Dict[str, Any]],
    audio_cfg: AudioConfig,
    mask_cfg: MaskConfig,
    generator: Optional[torch.Generator] = None,
) -> Dict[str, Any]:
    """Pad batch Log-Mels and generate 1D contiguous block masks."""
    bsz = len(batch)
    n_tokens_list = [item["n_tokens"] for item in batch]
    max_tokens = max(n_tokens_list)
    max_frames = max_tokens * audio_cfg.patch_size
    n_mels = audio_cfg.n_mels

    mels = torch.zeros((bsz, max_frames, n_mels), dtype=torch.float32)
    for b, item in enumerate(batch):
        m = item["mel"]
        mels[b, : m.size(0)] = m

    valid_tokens = torch.tensor(n_tokens_list, dtype=torch.long)
    context_mask, target_mask, pad_mask = sample_batch_masks(
        valid_lengths=valid_tokens,
        max_tokens=max_tokens,
        cfg=mask_cfg,
        generator=generator,
    )

    return {
        "ids": [item["id"] for item in batch],
        "languages": [item["language"] for item in batch],
        "mel": mels,                    # [B, max_frames, n_mels]
        "valid_tokens": valid_tokens,   # [B]
        "context_mask": context_mask,   # [B, max_tokens]
        "target_mask": target_mask,     # [B, max_tokens]
        "pad_mask": pad_mask,           # [B, max_tokens]
    }
