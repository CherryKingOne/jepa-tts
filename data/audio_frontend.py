"""Audio frontend: 24kHz mono resampling, loudness normalization, and Log-Mel extraction."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torchaudio


@dataclass
class AudioConfig:
    """Audio and Log-Mel spectrogram parameters aligned with 24kHz Vocos standard."""

    sample_rate: int = 24000
    n_fft: int = 1024
    win_length: int = 1024
    hop_length: int = 256
    n_mels: int = 100
    f_min: float = 0.0
    f_max: Optional[float] = None
    log_min: float = 1e-7
    patch_size: int = 4
    min_duration_sec: float = 1.2
    max_duration_sec: float = 15.0


class AudioFrontend:
    """Convert raw audio files or waveforms into normalized Log-Mel spectrograms."""

    def __init__(self, cfg: AudioConfig, mel_mean: float = 0.0, mel_std: float = 1.0) -> None:
        self.cfg = cfg
        self.mel_mean = float(mel_mean)
        self.mel_std = float(mel_std)
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=cfg.sample_rate,
            n_fft=cfg.n_fft,
            win_length=cfg.win_length,
            hop_length=cfg.hop_length,
            f_min=cfg.f_min,
            f_max=cfg.f_max,
            n_mels=cfg.n_mels,
            power=1.0,
            center=True,
        )

    def load_audio(self, path: str | Path) -> torch.Tensor:
        """Load audio as mono float32 tensor resampled to target sample_rate. Shape: [1, T_wav]."""
        wav_np, sr = sf.read(str(path), dtype="float32", always_2d=True)
        # Mix channels to mono: [T, C] -> [1, T]
        wav = torch.from_numpy(wav_np.mean(axis=1, keepdims=False)).unsqueeze(0)
        if sr != self.cfg.sample_rate:
            wav = torchaudio.functional.resample(wav, orig_freq=sr, new_freq=self.cfg.sample_rate)
        return self.normalize_peak(wav)

    @staticmethod
    def normalize_peak(wav: torch.Tensor, target_db: float = -1.0) -> torch.Tensor:
        """Peak-normalize waveform safely below clipping."""
        peak = wav.abs().max()
        if peak < 1e-6:
            return wav
        target_amp = 10.0 ** (target_db / 20.0)
        return wav * (target_amp / peak)

    def waveform_to_mel(self, wav: torch.Tensor, apply_norm: bool = True) -> torch.Tensor:
        """Extract Log-Mel spectrogram padded to patch_size multiple.

        Args:
            wav: Waveform tensor of shape [1, T_wav] or [T_wav].
        Returns:
            Log-Mel tensor of shape [T_mel, n_mels], where T_mel % patch_size == 0.
        """
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        # [1, n_mels, T_frames] -> [T_frames, n_mels]
        mel = self.mel_transform(wav).squeeze(0).transpose(0, 1)
        mel = torch.log(torch.clamp(mel, min=self.cfg.log_min))

        if apply_norm:
            mel = (mel - self.mel_mean) / max(self.mel_std, 1e-5)

        return self.pad_to_patch(mel, self.cfg.patch_size)

    @staticmethod
    def pad_to_patch(mel: torch.Tensor, patch_size: int) -> torch.Tensor:
        """Pad time frames on the right so T_mel is divisible by patch_size."""
        t_frames = mel.size(0)
        rem = t_frames % patch_size
        if rem == 0:
            return mel
        pad_len = patch_size - rem
        # Repeat the quiet edge frame or fill with minimum energy to avoid artificial jumps
        pad_val = mel[-1:].expand(pad_len, -1)
        return torch.cat([mel, pad_val], dim=0)

    def extract_from_file(self, path: str | Path, apply_norm: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
        """Load audio file and return (wav [1, T_wav], mel [T_mel, n_mels])."""
        wav = self.load_audio(path)
        mel = self.waveform_to_mel(wav, apply_norm=apply_norm)
        return wav, mel


def trim_silence(
    wav: np.ndarray,
    sr: int,
    top_db: float = 35.0,
    keep_margin_sec: float = 0.08,
) -> np.ndarray:
    """Trim excessive leading/trailing silence while keeping natural breath margins."""
    if wav.size == 0:
        return wav
    frame_len = max(1, int(0.02 * sr))
    hop = max(1, int(0.01 * sr))
    # Compute short-time RMS energy per frame
    n_frames = max(1, 1 + max(0, len(wav) - frame_len) // hop)
    rms = np.empty(n_frames, dtype=np.float32)
    for i in range(n_frames):
        seg = wav[i * hop : i * hop + frame_len]
        rms[i] = float(np.sqrt(np.mean(seg * seg) + 1e-12))

    peak_rms = float(np.max(rms))
    if peak_rms < 1e-6:
        return np.empty(0, dtype=np.float32)

    threshold = peak_rms * (10.0 ** (-top_db / 20.0))
    active = np.where(rms >= threshold)[0]
    if active.size == 0:
        return np.empty(0, dtype=np.float32)

    margin = int(keep_margin_sec * sr)
    start = max(0, int(active[0] * hop) - margin)
    end = min(len(wav), int(active[-1] * hop + frame_len) + margin)
    return wav[start:end]


def high_freq_ratio(wav: np.ndarray, sr: int, cutoff_hz: float = 6000.0) -> Optional[float]:
    """Estimate fraction of spectral energy above cutoff_hz to detect upsampled low-bandwidth audio."""
    if sr < int(cutoff_hz * 2) or len(wav) < 2048:
        return None
    spec = np.abs(np.fft.rfft(wav[: min(len(wav), sr * 5)])) ** 2
    freqs = np.fft.rfftfreq(min(len(wav), sr * 5), d=1.0 / sr)
    total_energy = float(np.sum(spec) + 1e-12)
    high_energy = float(np.sum(spec[freqs >= cutoff_hz]))
    return high_energy / total_energy
