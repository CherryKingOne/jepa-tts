"""Evaluate Stage 1 Speech-JEPA: collapse health check, linear probes (language & speaker), and PCA plot."""

import argparse
from collections import Counter
from pathlib import Path
import random
import sys
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.audio_frontend import AudioConfig
from data.dataset import Stage1AudioDataset
from data.paths import (
    apply_version_prefix,
    find_latest_version_ckpt,
    find_project_root,
    normalize_version_tag,
    resolve_project_path,
)
from models.blocks import select_device
from models.checkpoint import load_checkpoint
from models.speech_jepa import SpeechJEPA, SpeechJEPAConfig


def collate_full_mel(batch: List[dict], patch_size: int, n_mels: int) -> dict:
    """Collate variable-length normalized Mel spectrograms for feature extraction."""
    bsz = len(batch)
    n_toks = [item["n_tokens"] for item in batch]
    max_toks = max(n_toks)
    mels = torch.zeros((bsz, max_toks * patch_size, n_mels), dtype=torch.float32)
    pad_mask = torch.zeros((bsz, max_toks), dtype=torch.bool)
    for b, item in enumerate(batch):
        m = item["mel"]
        mels[b, : m.size(0)] = m
        pad_mask[b, : item["n_tokens"]] = True
    return {
        "ids": [item["id"] for item in batch],
        "languages": [item["language"] for item in batch],
        "mel": mels,
        "pad_mask": pad_mask,
    }


def train_linear_probe(
    feats: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
    steps: int = 300,
    lr: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float]:
    """Fit a simple linear classifier on frozen embeddings using an 80/20 split."""
    n = feats.size(0)
    rng = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=rng)
    split = max(1, int(0.8 * n))
    tr_idx, va_idx = perm[:split], perm[split:]
    if va_idx.numel() == 0:
        va_idx = tr_idx

    # Standardize features on train split for clean linear optimization
    mu = feats[tr_idx].mean(dim=0, keepdim=True)
    sd = feats[tr_idx].std(dim=0, keepdim=True).clamp_min(1e-5)
    x_tr = (feats[tr_idx] - mu) / sd
    x_va = (feats[va_idx] - mu) / sd
    y_tr, y_va = labels[tr_idx], labels[va_idx]

    clf = nn.Linear(feats.size(1), num_classes)
    opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(steps):
        logits = clf(x_tr)
        loss = F.cross_entropy(logits, y_tr)
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        tr_acc = float((clf(x_tr).argmax(dim=-1) == y_tr).float().mean().item())
        va_acc = float((clf(x_va).argmax(dim=-1) == y_va).float().mean().item())
    return tr_acc, va_acc


def save_probe_report(
    token_stds: np.ndarray,
    utterance_feats: np.ndarray,
    languages: List[str],
    out_path: Path,
) -> None:
    """Plot latent channel std histogram and 2D PCA across language groups."""
    plt.rcParams["font.sans-serif"] = ["PingFang SC", "Hiragino Sans GB", "STHeiti", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150)

    # 1. Channel std histogram
    axes[0].hist(token_stds, bins=30, color="#2563EB", alpha=0.85, edgecolor="white")
    axes[0].axvline(float(token_stds.mean()), color="#EF4444", linestyle="--", label=f"Mean={token_stds.mean():.3f}")
    axes[0].set_title("Teacher 隐空间各维度标准差分布 (无塌缩检查)")
    axes[0].set_xlabel("通道标准差 (Std)")
    axes[0].set_ylabel("通道数量")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    # 2. 2D PCA via SVD
    centered = utterance_feats - utterance_feats.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    proj = centered @ vt[:2].T  # [N, 2]

    groups = {
        "中文 zh": ("#EF4444", lambda lg: lg == "zh"),
        "英语 en": ("#2563EB", lambda lg: lg == "en"),
        "日语 ja": ("#10B981", lambda lg: lg == "ja"),
        "韩语 ko": ("#F59E0B", lambda lg: lg == "ko"),
        "中国方言": ("#8B5CF6", lambda lg: lg not in {"zh", "en", "ja", "ko"}),
    }
    for label, (color, pred) in groups.items():
        mask = np.array([pred(lg) for lg in languages])
        if mask.any():
            axes[1].scatter(proj[mask, 0], proj[mask, 1], s=14, alpha=0.55, c=color, label=f"{label} ({int(mask.sum())})")

    axes[1].set_title("冻结 Speech-JEPA 句级特征 2D PCA 分布")
    axes[1].set_xlabel("PC1")
    axes[1].set_ylabel("PC2")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(alpha=0.25)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    project_root = find_project_root(Path(__file__))
    parser = argparse.ArgumentParser(description="Probe Stage 1 Speech-JEPA representations.")
    parser.add_argument("--ckpt", type=str, default=None, help="Explicit Stage 1 ckpt; defaults to latest versioned ckpt.")
    parser.add_argument("--version", type=str, default="auto", help="Version tag (e.g. v2, v3, auto).")
    parser.add_argument("--max-clips", type=int, default=1200, help="Max clips to evaluate for speed.")
    parser.add_argument("--out", type=str, default="outputs/stage1_probe_report.png")
    args = parser.parse_args()

    if args.ckpt is not None:
        ckpt_path = resolve_project_path(args.ckpt, project_root=project_root, prefer_existing_cwd=True)
        ckpt_tag = ""
    else:
        ckpt_path, ckpt_tag = find_latest_version_ckpt(
            resolve_project_path("checkpoints/stage1/latest.safetensors", project_root=project_root),
            requested_version=args.version,
        )

    device = select_device()
    state_dict, meta = load_checkpoint(ckpt_path, device="cpu")
    version_tag = (
        normalize_version_tag(args.version)
        if args.version.strip().lower() != "auto"
        else str(meta.get("version") or ckpt_tag)
    )
    out_path = resolve_project_path(args.out, project_root=project_root)
    if args.out == "outputs/stage1_probe_report.png" and version_tag:
        out_path = out_path.parent / apply_version_prefix(out_path.name, version_tag)
    print(f"[Probe] ckpt={ckpt_path} | version={version_tag or 'unversioned'}")
    cfg = meta["config"]
    mel_stats = meta["mel_stats"]

    audio_cfg = AudioConfig(**cfg["audio"])
    model_cfg = SpeechJEPAConfig(n_mels=audio_cfg.n_mels, patch_size=audio_cfg.patch_size, **cfg["model"])
    model = SpeechJEPA(model_cfg).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    dataset = Stage1AudioDataset(
        manifest_path=resolve_project_path(cfg["data"]["manifest_path"], project_root=project_root),
        data_root=resolve_project_path(cfg["data"]["data_root"], project_root=project_root),
        audio_cfg=audio_cfg,
        mel_mean=mel_stats["mel_mean"],
        mel_std=mel_stats["mel_std"],
        max_duration_sec=float(cfg["train"]["max_crop_sec"]),
    )
    if len(dataset.records) > args.max_clips:
        rng = random.Random(42)
        dataset.records = rng.sample(dataset.records, args.max_clips)

    loader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=False,
        num_workers=0,
        collate_fn=lambda b: collate_full_mel(b, audio_cfg.patch_size, audio_cfg.n_mels),
    )

    rec_by_id = {r["id"]: r for r in dataset.records}
    utt_feats_list: List[torch.Tensor] = []
    token_samples: List[torch.Tensor] = []
    utt_langs: List[str] = []
    utt_speakers: List[str] = []

    with torch.no_grad():
        for batch in loader:
            mel = batch["mel"].to(device)
            pad_mask = batch["pad_mask"].to(device)
            z_all = model.extract_target_latents(mel, pad_mask=pad_mask)  # [B, N, D]

            # Masked mean pool per utterance
            mask_f = pad_mask.unsqueeze(-1).float()
            pooled = (z_all * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)
            utt_feats_list.append(pooled.cpu())

            valid_toks = z_all[pad_mask].cpu()
            if valid_toks.size(0) > 256:
                valid_toks = valid_toks[:: max(1, valid_toks.size(0) // 256)]
            token_samples.append(valid_toks)

            for uid, lg in zip(batch["ids"], batch["languages"]):
                utt_langs.append(lg)
                utt_speakers.append(rec_by_id[uid]["speaker"])

    utt_feats = torch.cat(utt_feats_list, dim=0)
    tok_feats = torch.cat(token_samples, dim=0)
    token_stds = tok_feats.std(dim=0, unbiased=False).numpy()
    dead_ratio = float((token_stds < 0.05).mean() * 100.0)

    centered = tok_feats - tok_feats.mean(dim=0, keepdim=True)
    sing_vals = torch.linalg.svdvals(centered.float())
    probs = (sing_vals ** 2) / (sing_vals ** 2).sum().clamp_min(1e-12)
    eff_rank = float(torch.exp(-(probs * torch.log(probs.clamp_min(1e-12))).sum()).item())
    mean_bias_ratio = float(tok_feats.mean(dim=0).norm().item() / max(1e-6, tok_feats.norm(dim=1).mean().item()))

    print("=== Stage 1 Collapse & Feature Health Check ===")
    print(f"Evaluated clips: {utt_feats.size(0)} | Token samples: {tok_feats.size(0)}")
    print(
        f"Channel std -> mean: {token_stds.mean():.4f} | min: {token_stds.min():.4f} | "
        f"max: {token_stds.max():.4f} | dead (<0.05): {dead_ratio:.1f}%"
    )
    print(
        f"Geometry (SADL check) -> EffectiveRank: {eff_rank:.1f}/{tok_feats.size(1)} "
        f"({100.0 * eff_rank / tok_feats.size(1):.1f}%) | shared_bias_ratio: {100.0 * mean_bias_ratio:.1f}%"
    )

    # Probe 1: Language group classification (zh, en, ja, ko, dialect)
    lang_groups = [lg if lg in {"zh", "en", "ja", "ko"} else "dialect" for lg in utt_langs]
    uniq_langs = sorted(set(lang_groups))
    lang_to_id = {k: i for i, k in enumerate(uniq_langs)}
    y_lang = torch.tensor([lang_to_id[g] for g in lang_groups], dtype=torch.long)
    tr_acc, va_acc = train_linear_probe(utt_feats, y_lang, num_classes=len(uniq_langs))
    chance_lang = max(Counter(lang_groups).values()) / float(len(lang_groups))
    print(f"Linear Probe [Language 5-way] -> train acc: {tr_acc:.3f} | val acc: {va_acc:.3f} (majority baseline: {chance_lang:.3f})")

    # Probe 2: Speaker classification on top speakers with >= 5 clips
    spk_counts = Counter(utt_speakers)
    top_spks = [spk for spk, cnt in spk_counts.most_common(20) if cnt >= 5]
    if len(top_spks) >= 2:
        spk_to_id = {s: i for i, s in enumerate(top_spks)}
        keep_idx = [i for i, s in enumerate(utt_speakers) if s in spk_to_id]
        y_spk = torch.tensor([spk_to_id[utt_speakers[i]] for i in keep_idx], dtype=torch.long)
        tr_s, va_s = train_linear_probe(utt_feats[keep_idx], y_spk, num_classes=len(top_spks))
        chance_spk = max(Counter(y_spk.tolist()).values()) / float(len(keep_idx))
        print(
            f"Linear Probe [Speaker {len(top_spks)}-way, n={len(keep_idx)}] -> "
            f"train acc: {tr_s:.3f} | val acc: {va_s:.3f} (majority baseline: {chance_spk:.3f})"
        )

    save_probe_report(token_stds, utt_feats.numpy(), utt_langs, out_path)
    print(f"Saved probe report plot to {out_path}")


if __name__ == "__main__":
    main()
