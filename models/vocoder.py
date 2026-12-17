"""Vocos frequency-domain neural vocoder, MR-STFT + MPD discriminators, STFT losses, and pretrained 24kHz loader."""

from dataclasses import asdict, dataclass
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

from data.audio_frontend import AudioConfig
from models.checkpoint import load_checkpoint, save_checkpoint

PRETRAINED_VOCOS_URL = "https://modelscope.cn/models/pengzhendong/vocos-mel-24khz/resolve/master/pytorch_model.bin"


@dataclass
class VocosConfig:
    """Architecture hyperparameters for Vocos."""

    n_mels: int = 100
    n_fft: int = 1024
    win_length: int = 1024
    hop_length: int = 256
    dim: int = 512
    intermediate_dim: int = 1536
    num_layers: int = 8
    kernel_size: int = 7
    expects_normalized: bool = True


class ConvNeXtBlock1D(nn.Module):
    """1D ConvNeXt block operating at Mel frame rate."""

    def __init__(self, dim: int, intermediate_dim: int, kernel_size: int = 7, layer_scale_init: float = 1e-6) -> None:
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, intermediate_dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(intermediate_dim, dim)
        self.gamma = nn.Parameter(torch.full((dim,), layer_scale_init))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass on [B, dim, T]."""
        residual = x
        x = self.dwconv(x)
        x = x.transpose(1, 2)  # [B, T, dim]
        x = self.norm(x)
        x = self.pwconv2(self.act(self.pwconv1(x)))
        x = self.gamma * x
        x = x.transpose(1, 2)  # [B, dim, T]
        return residual + x


class ISTFTHead(nn.Module):
    """Predict complex STFT magnitude and phase, then invert directly to waveform."""

    def __init__(self, dim: int, n_fft: int, hop_length: int, win_length: int) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.out = nn.Linear(dim, n_fft + 2)
        self.register_buffer("window", torch.hann_window(win_length), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Convert [B, dim, T_frames] -> [B, T_wav]."""
        proj = self.out(x.transpose(1, 2)).transpose(1, 2)  # [B, n_fft + 2, T]
        log_mag, phase = proj.chunk(2, dim=1)
        mag = torch.exp(torch.clamp(log_mag, min=-12.0, max=6.0))
        real = mag * torch.cos(phase)
        imag = mag * torch.sin(phase)
        spec = torch.complex(real, imag)  # [B, n_fft // 2 + 1, T]
        win = self.window.to(device=spec.device, dtype=real.dtype)
        return torch.istft(
            spec,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=win,
            center=True,
        )


class Vocos(nn.Module):
    """Lightweight ConvNeXt + ISTFT neural vocoder aligned with AudioFrontend."""

    def __init__(self, cfg: VocosConfig, mel_mean: float = 0.0, mel_std: float = 1.0) -> None:
        super().__init__()
        self.cfg = cfg
        self.register_buffer("mel_mean", torch.tensor(float(mel_mean)), persistent=True)
        self.register_buffer("mel_std", torch.tensor(float(mel_std)), persistent=True)

        self.embed = nn.Conv1d(cfg.n_mels, cfg.dim, kernel_size=7, padding=3)
        self.norm = nn.LayerNorm(cfg.dim, eps=1e-6)
        self.convnext = nn.ModuleList(
            [
                ConvNeXtBlock1D(
                    dim=cfg.dim,
                    intermediate_dim=cfg.intermediate_dim,
                    kernel_size=cfg.kernel_size,
                    layer_scale_init=1.0 / max(1, cfg.num_layers),
                )
                for _ in range(cfg.num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(cfg.dim, eps=1e-6)
        self.head = ISTFTHead(cfg.dim, cfg.n_fft, cfg.hop_length, cfg.win_length)

    def forward(self, mel: torch.Tensor, is_normalized: bool = True) -> torch.Tensor:
        """Convert Log-Mel [B, T_mel, n_mels] -> waveform [B, T_wav]."""
        if self.cfg.expects_normalized and not is_normalized:
            mel = (mel - self.mel_mean) / torch.clamp(self.mel_std, min=1e-5)
        elif not self.cfg.expects_normalized and is_normalized:
            mel = mel * torch.clamp(self.mel_std, min=1e-5) + self.mel_mean
        x = self.embed(mel.transpose(1, 2))  # [B, dim, T]
        x = self.norm(x.transpose(1, 2)).transpose(1, 2)
        for blk in self.convnext:
            x = blk(x)
        x = self.final_norm(x.transpose(1, 2)).transpose(1, 2)
        return self.head(x)


class STFTDiscriminator1D(nn.Module):
    """Fast 1D complex+log-mag STFT discriminator (GPU/MPS friendly without weight_norm overhead)."""

    def __init__(self, n_fft: int, hop_length: int, win_length: int) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.register_buffer("window", torch.hann_window(win_length), persistent=False)

        in_ch = (n_fft // 2 + 1) * 3  # real + imag + log-magnitude
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(in_ch, 128, kernel_size=5, padding=2),
                nn.Conv1d(128, 128, kernel_size=5, stride=2, padding=2),
                nn.Conv1d(128, 128, kernel_size=5, stride=2, padding=2),
                nn.Conv1d(128, 128, kernel_size=3, padding=1),
            ]
        )
        self.conv_post = nn.Conv1d(128, 1, kernel_size=3, padding=1)

    def spectrogram_features(self, wav: torch.Tensor) -> torch.Tensor:
        win = self.window.to(device=wav.device, dtype=wav.dtype)
        spec = torch.stft(
            wav,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=win,
            return_complex=True,
        )
        log_mag = torch.log(spec.abs().clamp_min(1e-5))
        return torch.cat([spec.real, spec.imag, log_mag], dim=1)  # [B, 3 * F, T]

    def forward(self, wav: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        x = self.spectrogram_features(wav)
        fmap: List[torch.Tensor] = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            fmap.append(x)
        logits = self.conv_post(x)
        fmap.append(logits)
        return logits.flatten(1), fmap


class MultiResSTFTDiscriminator(nn.Module):
    """Multi-resolution 1D complex STFT discriminator (2 scales) for crisp high-frequency phase."""

    def __init__(self) -> None:
        super().__init__()
        self.discriminators = nn.ModuleList(
            [
                STFTDiscriminator1D(n_fft=512, hop_length=128, win_length=512),
                STFTDiscriminator1D(n_fft=1024, hop_length=256, win_length=1024),
            ]
        )

    def forward_single(self, wav: torch.Tensor) -> Tuple[List[torch.Tensor], List[List[torch.Tensor]]]:
        outs, fmaps = [], []
        for disc in self.discriminators:
            out, fm = disc(wav)
            outs.append(out)
            fmaps.append(fm)
        return outs, fmaps

    def forward(self, real_wav: torch.Tensor, fake_wav: torch.Tensor) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[List[torch.Tensor]], List[List[torch.Tensor]]]:
        real_outs, real_fmaps = self.forward_single(real_wav)
        fake_outs, fake_fmaps = self.forward_single(fake_wav)
        return real_outs, fake_outs, real_fmaps, fake_fmaps


class PeriodDiscriminator1D(nn.Module):
    """Fast 1D periodic waveform discriminator folding time by integer period p."""

    def __init__(self, period: int) -> None:
        super().__init__()
        self.period = period
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(1, 32, kernel_size=5, stride=3, padding=2),
                nn.Conv1d(32, 64, kernel_size=5, stride=3, padding=2),
                nn.Conv1d(64, 128, kernel_size=5, stride=3, padding=2),
                nn.Conv1d(128, 256, kernel_size=3, stride=1, padding=1),
            ]
        )
        self.conv_post = nn.Conv1d(256, 1, kernel_size=3, padding=1)

    def forward(self, wav: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        bsz, n_samples = wav.shape
        p = self.period
        rem = n_samples % p
        if rem != 0:
            wav = F.pad(wav, (0, p - rem), mode="reflect")
            n_samples = wav.size(1)
        # Group each phase offset 0..p-1 into the batch axis so Conv1d shares weights identically to (k,1) Conv2d
        x = wav.view(bsz, n_samples // p, p).transpose(1, 2).reshape(bsz * p, 1, n_samples // p)
        fmap: List[torch.Tensor] = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            fmap.append(x.view(bsz, p * x.size(1), x.size(2)))
        logits = self.conv_post(x)
        fmap.append(logits.view(bsz, p * logits.size(1), logits.size(2)))
        return logits.view(bsz, -1), fmap


class MultiPeriodDiscriminator(nn.Module):
    """Multi-period waveform discriminator eliminating periodic glottal buzz."""

    def __init__(self, periods: Tuple[int, ...] = (2, 3, 5, 7)) -> None:
        super().__init__()
        self.discriminators = nn.ModuleList([PeriodDiscriminator1D(p) for p in periods])

    def forward_single(self, wav: torch.Tensor) -> Tuple[List[torch.Tensor], List[List[torch.Tensor]]]:
        outs, fmaps = [], []
        for disc in self.discriminators:
            out, fm = disc(wav)
            outs.append(out)
            fmaps.append(fm)
        return outs, fmaps


class VocosDiscriminator(nn.Module):
    """Combined MR-STFT + Multi-Period discriminator for balanced phase and harmonicity."""

    def __init__(self, use_mpd: bool = True, periods: Tuple[int, ...] = (2, 3, 5, 7)) -> None:
        super().__init__()
        self.mrd = MultiResSTFTDiscriminator()
        self.mpd = MultiPeriodDiscriminator(periods=periods) if use_mpd else None

    def forward_single(self, wav: torch.Tensor) -> Tuple[List[torch.Tensor], List[List[torch.Tensor]]]:
        outs, fmaps = self.mrd.forward_single(wav)
        if self.mpd is not None:
            p_outs, p_fmaps = self.mpd.forward_single(wav)
            outs.extend(p_outs)
            fmaps.extend(p_fmaps)
        return outs, fmaps

    def forward(self, real_wav: torch.Tensor, fake_wav: torch.Tensor) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[List[torch.Tensor]], List[List[torch.Tensor]]]:
        real_outs, real_fmaps = self.forward_single(real_wav)
        fake_outs, fake_fmaps = self.forward_single(fake_wav)
        return real_outs, fake_outs, real_fmaps, fake_fmaps


class MultiResSTFTLoss(nn.Module):
    """Spectral convergence + log-magnitude L1 loss across multiple STFT resolutions."""

    def __init__(self, resolutions: Tuple[Tuple[int, int, int], ...] = ((512, 128, 512), (1024, 256, 1024), (2048, 512, 2048))) -> None:
        super().__init__()
        self.resolutions = resolutions
        for i, (_, _, win_len) in enumerate(resolutions):
            self.register_buffer(f"win_{i}", torch.hann_window(win_len), persistent=False)

    def forward(self, pred_wav: torch.Tensor, target_wav: torch.Tensor) -> torch.Tensor:
        total = pred_wav.new_tensor(0.0)
        for i, (n_fft, hop, win_len) in enumerate(self.resolutions):
            win = getattr(self, f"win_{i}").to(device=pred_wav.device, dtype=pred_wav.dtype)
            p_mag = torch.stft(pred_wav, n_fft=n_fft, hop_length=hop, win_length=win_len, window=win, return_complex=True).abs()
            t_mag = torch.stft(target_wav, n_fft=n_fft, hop_length=hop, win_length=win_len, window=win, return_complex=True).abs()
            sc_loss = torch.linalg.norm(t_mag - p_mag, ord="fro", dim=(-2, -1)) / (
                torch.linalg.norm(t_mag, ord="fro", dim=(-2, -1)) + 1e-5
            )
            log_loss = F.l1_loss(torch.log(p_mag.clamp_min(1e-5)), torch.log(t_mag.clamp_min(1e-5)))
            total = total + sc_loss.mean() + log_loss
        return total / float(len(self.resolutions))


def mel_to_wav_griffin_lim(mel: torch.Tensor, audio_cfg: AudioConfig, n_iter: int = 48) -> torch.Tensor:
    """Fallback non-neural Mel -> waveform baseline using InverseMelScale + GriffinLim."""
    device = mel.device
    if mel.dim() == 2:
        mel = mel.unsqueeze(0)
    lin_mel = torch.exp(mel).transpose(1, 2)  # [B, n_mels, T]
    inv_mel = torchaudio.transforms.InverseMelScale(
        n_stft=audio_cfg.n_fft // 2 + 1,
        n_mels=audio_cfg.n_mels,
        sample_rate=audio_cfg.sample_rate,
        f_min=audio_cfg.f_min,
        f_max=audio_cfg.f_max,
    ).to(device)
    gl = torchaudio.transforms.GriffinLim(
        n_fft=audio_cfg.n_fft,
        win_length=audio_cfg.win_length,
        hop_length=audio_cfg.hop_length,
        power=1.0,
        n_iter=n_iter,
    ).to(device)
    spec = inv_mel(lin_mel)
    return gl(spec)


def remap_pretrained_vocos_state(raw_state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Map ModelScope/Charactr vocos-mel-24khz keys onto our Vocos module names."""
    mapped: Dict[str, torch.Tensor] = {}
    for key, tensor in raw_state.items():
        if key.startswith("feature_extractor.") or key == "head.istft.window":
            continue
        if key.startswith("backbone.final_layer_norm."):
            new_key = "final_norm." + key[len("backbone.final_layer_norm.") :]
        elif key.startswith("backbone."):
            new_key = key[len("backbone.") :]
        elif key.startswith("head.out."):
            new_key = key
        else:
            continue
        mapped[new_key] = tensor
    return mapped


def download_pretrained_vocos_24khz(
    out_path: Path,
    mel_mean: float = 0.0,
    mel_std: float = 1.0,
    url: str = PRETRAINED_VOCOS_URL,
) -> Path:
    """Download ModelScope 24kHz Vocos weights and convert cleanly to .safetensors."""
    cfg = VocosConfig(
        n_mels=100,
        n_fft=1024,
        win_length=1024,
        hop_length=256,
        dim=512,
        intermediate_dim=1536,
        num_layers=8,
        kernel_size=7,
        expects_normalized=False,
    )
    print(f"Downloading pretrained Vocos-24kHz from ModelScope -> {out_path} ...")
    with tempfile.TemporaryDirectory() as tmp_dir:
        bin_path = Path(tmp_dir) / "pytorch_model.bin"
        resp = requests.get(url, stream=True, timeout=60)
        resp.raise_for_status()
        with open(bin_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
        raw_state = torch.load(bin_path, map_location="cpu", weights_only=True)

    mapped = remap_pretrained_vocos_state(raw_state)
    vocos = Vocos(cfg, mel_mean=mel_mean, mel_std=mel_std)
    missing, unexpected = vocos.load_state_dict(mapped, strict=False)
    if unexpected or set(missing) != {"mel_mean", "mel_std"}:
        raise RuntimeError(f"Unexpected pretrained Vocos state mismatch: missing={missing}, unexpected={unexpected}")

    meta = {
        "source": "modelscope:pengzhendong/vocos-mel-24khz",
        "expects_normalized": False,
        "vocoder_config": asdict(cfg),
        "audio": {
            "sample_rate": 24000,
            "n_fft": 1024,
            "win_length": 1024,
            "hop_length": 256,
            "n_mels": 100,
            "f_min": 0.0,
            "f_max": None,
            "log_min": 1e-7,
        },
        "mel_stats": {"mel_mean": float(mel_mean), "mel_std": float(mel_std)},
    }
    return save_checkpoint(out_path, vocos.state_dict(), meta)


def load_vocos_checkpoint(
    ckpt_path: Path,
    device: torch.device,
    mel_stats: Optional[Dict[str, float]] = None,
) -> Tuple[Vocos, Dict[str, Any]]:
    """Load either a from-scratch or pretrained .safetensors Vocos checkpoint."""
    state, meta = load_checkpoint(ckpt_path, device="cpu")
    meta_cfg = meta.get("config", {})
    vcfg = meta.get("vocoder_config") or meta_cfg.get("vocoder", {})
    acfg = meta.get("audio") or meta_cfg.get("audio", {})
    expects_normalized = bool(
        meta.get("expects_normalized", vcfg.get("expects_normalized", True))
    )
    voc_cfg = VocosConfig(
        n_mels=int(vcfg.get("n_mels", acfg.get("n_mels", 100))),
        n_fft=int(vcfg.get("n_fft", acfg.get("n_fft", 1024))),
        win_length=int(vcfg.get("win_length", acfg.get("win_length", 1024))),
        hop_length=int(vcfg.get("hop_length", acfg.get("hop_length", 256))),
        dim=int(vcfg.get("dim", 512)),
        intermediate_dim=int(vcfg.get("intermediate_dim", 1536)),
        num_layers=int(vcfg.get("num_layers", 8)),
        kernel_size=int(vcfg.get("kernel_size", 7)),
        expects_normalized=expects_normalized,
    )
    ckpt_stats = meta.get("mel_stats", {})
    vocos = Vocos(
        voc_cfg,
        mel_mean=float(ckpt_stats.get("mel_mean", 0.0)),
        mel_std=float(ckpt_stats.get("mel_std", 1.0)),
    ).to(device)
    vocos.load_state_dict(state, strict=True)
    if mel_stats is not None and not expects_normalized:
        vocos.mel_mean.fill_(float(mel_stats["mel_mean"]))
        vocos.mel_std.fill_(float(mel_stats["mel_std"]))
    vocos.eval()
    return vocos, meta
