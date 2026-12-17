"""From-scratch Vocos neural vocoder trainer aligned with AudioFrontend (24kHz, hop=256, 100-mel)."""

import argparse
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Dict, List

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchaudio
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.audio_frontend import AudioConfig, AudioFrontend
from data.dataset import LanguageTemperatureSampler, load_manifest
from data.paths import (
    apply_version_prefix,
    find_project_root,
    pick_next_version,
    resolve_project_path,
    resolve_versioned_dir,
)
from models.blocks import select_device
from models.checkpoint import save_checkpoint
from models.vocoder import MultiResSTFTLoss, Vocos, VocosConfig, VocosDiscriminator


class VocoderCropDataset(Dataset):
    """Yield fixed-length raw waveform segments whose STFT matches crop_frames exactly."""

    def __init__(
        self,
        manifest_path: Path,
        data_root: Path,
        audio_cfg: AudioConfig,
        crop_frames: int = 100,
    ) -> None:
        self.records = load_manifest(manifest_path)
        self.data_root = data_root
        self.audio_cfg = audio_cfg
        self.frontend = AudioFrontend(audio_cfg)
        # With center=True STFT, length = (crop_frames - 1) * hop_length yields exact crop_frames frames
        self.crop_samples = (crop_frames - 1) * audio_cfg.hop_length

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> torch.Tensor:
        rec = self.records[idx]
        wav = self.frontend.load_audio(self.data_root / rec["audio"]).squeeze(0)  # [T_wav]
        if wav.numel() < self.crop_samples:
            wav = F.pad(wav, (0, self.crop_samples - wav.numel()))
        elif wav.numel() > self.crop_samples:
            start = random.randint(0, wav.numel() - self.crop_samples)
            wav = wav[start : start + self.crop_samples]
        return wav


def cosine_lr(step: int, total_steps: int, max_lr: float, min_lr: float) -> float:
    progress = min(max(float(step) / float(max(1, total_steps)), 0.0), 1.0)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def hinge_disc_loss(real_outs: List[torch.Tensor], fake_outs: List[torch.Tensor]) -> torch.Tensor:
    loss = real_outs[0].new_tensor(0.0)
    for r, f in zip(real_outs, fake_outs):
        loss = loss + torch.mean(F.relu(1.0 - r)) + torch.mean(F.relu(1.0 + f))
    return loss / float(len(real_outs))


def hinge_gen_loss(fake_outs: List[torch.Tensor]) -> torch.Tensor:
    loss = fake_outs[0].new_tensor(0.0)
    for f in fake_outs:
        loss = loss + torch.mean(F.relu(1.0 - f))
    return loss / float(len(fake_outs))


def feature_matching_loss(real_fmaps: List[List[torch.Tensor]], fake_fmaps: List[List[torch.Tensor]]) -> torch.Tensor:
    loss = real_fmaps[0][0].new_tensor(0.0)
    count = 0
    for r_list, f_list in zip(real_fmaps, fake_fmaps):
        for r_feat, f_feat in zip(r_list, f_list):
            loss = loss + F.l1_loss(f_feat, r_feat.detach())
            count += 1
    return loss / float(max(1, count))


def main() -> None:
    project_root = find_project_root(Path(__file__))
    parser = argparse.ArgumentParser(description="Train from-scratch Vocos vocoder.")
    parser.add_argument("--config", type=str, default="configs/stage3_flow.yaml")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--version", type=str, default="auto", help="Version prefix tag (e.g. v1, v2, auto).")
    args = parser.parse_args()

    cfg = yaml.safe_load(resolve_project_path(args.config, project_root, prefer_existing_cwd=True).read_text(encoding="utf-8"))
    vcfg = cfg["vocoder"]
    acfg = AudioConfig(**cfg["audio"])

    total_steps = args.steps if args.steps is not None else int(vcfg["total_steps"])
    batch_size = args.batch_size if args.batch_size is not None else int(vcfg["batch_size"])
    num_workers = args.num_workers if args.num_workers is not None else int(vcfg["num_workers"])

    random.seed(int(vcfg["seed"]))
    np.random.seed(int(vcfg["seed"]))
    torch.manual_seed(int(vcfg["seed"]))

    device = select_device()
    mel_stats = json.loads(resolve_project_path(cfg["data"]["mel_stats_path"], project_root).read_text(encoding="utf-8"))
    manifest_path = resolve_project_path(cfg["data"]["manifest_path"], project_root)
    data_root = resolve_project_path(cfg["data"]["data_root"], project_root)

    dataset = VocoderCropDataset(manifest_path, data_root, acfg, crop_frames=int(vcfg["crop_frames"]))
    sampler = LanguageTemperatureSampler(dataset.records, alpha=0.6, num_samples=total_steps * batch_size, seed=int(vcfg["seed"]))
    loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=num_workers, drop_last=True)

    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=acfg.sample_rate,
        n_fft=acfg.n_fft,
        win_length=acfg.win_length,
        hop_length=acfg.hop_length,
        f_min=acfg.f_min,
        f_max=acfg.f_max,
        n_mels=acfg.n_mels,
        power=1.0,
        center=True,
    ).to(device)

    voc_cfg = VocosConfig(
        n_mels=acfg.n_mels,
        n_fft=acfg.n_fft,
        win_length=acfg.win_length,
        hop_length=acfg.hop_length,
        dim=int(vcfg["dim"]),
        intermediate_dim=int(vcfg["intermediate_dim"]),
        num_layers=int(vcfg["num_layers"]),
        kernel_size=int(vcfg["kernel_size"]),
    )
    gen = Vocos(voc_cfg, mel_mean=mel_stats["mel_mean"], mel_std=mel_stats["mel_std"]).to(device)
    disc = VocosDiscriminator(use_mpd=True).to(device)
    stft_loss_fn = MultiResSTFTLoss().to(device)

    disc_lr_ratio = float(vcfg.get("disc_lr_ratio", 0.2))
    opt_g = torch.optim.AdamW(gen.parameters(), lr=float(vcfg["lr"]), betas=(0.8, 0.99))
    opt_d = torch.optim.AdamW(disc.parameters(), lr=float(vcfg["lr"]) * disc_lr_ratio, betas=(0.8, 0.99))

    ckpt_base = resolve_project_path(vcfg["checkpoint_dir"], project_root)
    out_base = resolve_project_path(vcfg["output_dir"], project_root)
    version_tag = pick_next_version(
        args.version,
        search_roots=[ckpt_base.parent, out_base.parent],
        match_suffixes=[ckpt_base.name, out_base.name],
    )
    ckpt_dir = resolve_versioned_dir(ckpt_base, version_tag)
    out_dir = resolve_versioned_dir(out_base, version_tag)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Version] {version_tag or 'unversioned'} | ckpt_dir={ckpt_dir} | out_dir={out_dir}")

    print(f"[Project Root] {project_root} | device={device} | Vocos params={sum(p.numel() for p in gen.parameters()) / 1e6:.2f}M")

    t0 = time.time()
    warmup_gan = int(vcfg["warmup_gan_steps"])
    for step, wav_real in enumerate(loader, start=1):
        if step > total_steps:
            break
        lr = cosine_lr(step, total_steps, float(vcfg["lr"]), float(vcfg["min_lr"]))
        for pg in opt_g.param_groups:
            pg["lr"] = lr
        for pg in opt_d.param_groups:
            pg["lr"] = lr * disc_lr_ratio

        wav_real = wav_real.to(device)  # [B, T_wav]
        with torch.no_grad():
            mel_real = torch.log(torch.clamp(mel_transform(wav_real), min=acfg.log_min)).transpose(1, 2)  # [B, T_frames, n_mels]

        wav_fake = gen(mel_real, is_normalized=False)
        min_len = min(wav_real.size(1), wav_fake.size(1))
        wav_real = wav_real[:, :min_len]
        wav_fake = wav_fake[:, :min_len]

        # 1. Discriminator step (after warmup)
        d_loss_val = 0.0
        if step > warmup_gan:
            for p in disc.parameters():
                p.requires_grad_(True)
            r_outs, f_outs, _, _ = disc(wav_real, wav_fake.detach())
            d_loss = hinge_disc_loss(r_outs, f_outs)
            opt_d.zero_grad(set_to_none=True)
            d_loss.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
            opt_d.step()
            d_loss_val = float(d_loss.item())

        # 2. Generator step
        mel_fake = torch.log(torch.clamp(mel_transform(wav_fake), min=acfg.log_min)).transpose(1, 2)
        mel_l1 = F.l1_loss(mel_fake, mel_real)
        mr_stft = stft_loss_fn(wav_fake, wav_real)
        g_loss = float(vcfg["mel_loss_weight"]) * mel_l1 + float(vcfg["stft_loss_weight"]) * mr_stft

        adv_val = 0.0
        fm_val = 0.0
        if step > warmup_gan:
            for p in disc.parameters():
                p.requires_grad_(False)
            with torch.no_grad():
                _, r_fmaps = disc.forward_single(wav_real)
            f_outs, f_fmaps = disc.forward_single(wav_fake)
            adv = hinge_gen_loss(f_outs)
            fm = feature_matching_loss(r_fmaps, f_fmaps)
            g_loss = g_loss + float(vcfg["adv_loss_weight"]) * adv + float(vcfg["fm_loss_weight"]) * fm
            adv_val = float(adv.item())
            fm_val = float(fm.item())

        opt_g.zero_grad(set_to_none=True)
        g_loss.backward()
        torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0)
        opt_g.step()

        if step == 1 or step % int(vcfg["log_every"]) == 0 or step == total_steps:
            print(
                f"step {step:04d}/{total_steps:04d} | g={g_loss.item():.3f} "
                f"(mel={mel_l1.item():.4f}, stft={mr_stft.item():.3f}, fm={fm_val:.3f}, adv={adv_val:.3f}) | "
                f"d={d_loss_val:.3f} | lr={lr:.2e} | {time.time() - t0:.1f}s"
            )

        if step % int(vcfg["eval_every"]) == 0 or step == total_steps:
            sf.write(
                str(out_dir / apply_version_prefix(f"step_{step:04d}_real.wav", version_tag)),
                wav_real[0].detach().cpu().numpy(),
                acfg.sample_rate,
            )
            sf.write(
                str(out_dir / apply_version_prefix(f"step_{step:04d}_vocos.wav", version_tag)),
                np.clip(wav_fake[0].detach().cpu().numpy(), -1.0, 1.0),
                acfg.sample_rate,
            )

    meta = {
        "version": version_tag,
        "step": total_steps,
        "config": cfg,
        "mel_stats": mel_stats,
    }
    latest_path = save_checkpoint(ckpt_dir / apply_version_prefix("latest.safetensors", version_tag), gen.state_dict(), meta)
    print(f"Saved Vocos checkpoint to {latest_path}")


if __name__ == "__main__":
    main()
