"""Stage 1 training script: self-supervised Speech-JEPA pretraining on pure audio."""

import argparse
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.audio_frontend import AudioConfig
from data.dataset import LanguageTemperatureSampler, Stage1AudioDataset, collate_stage1
from data.masking import MaskConfig
from data.paths import (
    apply_version_prefix,
    find_project_root,
    pick_next_version,
    resolve_project_path,
    resolve_versioned_dir,
)
from models.blocks import select_device
from models.checkpoint import save_checkpoint
from models.losses import JEPALossConfig, compute_jepa_loss
from models.speech_jepa import SpeechJEPA, SpeechJEPAConfig


def set_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def cosine_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    """Linear warmup followed by cosine annealing."""
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def cosine_ema(step: int, total_steps: int, start_m: float, end_m: float) -> float:
    """Cosine schedule from start_m to end_m for EMA target teacher."""
    progress = min(max(float(step) / float(max(1, total_steps)), 0.0), 1.0)
    return end_m - (end_m - start_m) * 0.5 * (1.0 + math.cos(math.pi * progress))


def build_param_groups(model: SpeechJEPA, weight_decay: float) -> List[Dict]:
    """Separate decayed weights from biases and 1D normalization parameters."""
    decay, no_decay = [], []
    trainable = list(model.context_encoder.named_parameters()) + list(model.predictor.named_parameters())
    for name, param in trainable:
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "norm" in name or "bias" in name or "mask_token" in name:
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def save_training_curves(history: List[Dict[str, float]], out_path: Path) -> None:
    """Plot Stage 1 training loss, cosine similarity, and latent std diagnostics."""
    if not history:
        return
    plt.rcParams["font.sans-serif"] = ["PingFang SC", "Hiragino Sans GB", "STHeiti", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    steps = [h["step"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), dpi=150)

    axes[0].plot(steps, [h["total"] for h in history], label="Total Loss", color="#2563EB")
    axes[0].plot(steps, [h["pred"] for h in history], label="Pred Loss", color="#F59E0B", alpha=0.85)
    axes[0].set_title("Stage 1 损失曲线")
    axes[0].set_xlabel("Step")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(steps, [h["cos"] for h in history], color="#10B981")
    axes[1].set_title("预测与老师特征余弦相似度")
    axes[1].set_xlabel("Step")
    axes[1].set_ylim(-0.1, 1.0)
    axes[1].grid(alpha=0.25)

    axes[2].plot(steps, [h["ctx_std"] for h in history], label="Student Std", color="#8B5CF6")
    axes[2].plot(steps, [h["tgt_std"] for h in history], label="Teacher Std", color="#EF4444", linestyle="--")
    axes[2].set_title("隐空间通道标准差 (防塌缩监控)")
    axes[2].set_xlabel("Step")
    axes[2].legend()
    axes[2].grid(alpha=0.25)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    project_root = find_project_root(Path(__file__))
    parser = argparse.ArgumentParser(description="Train Stage 1 Speech-JEPA.")
    parser.add_argument("--config", type=str, default="configs/stage1_jepa.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--amp", action="store_true", help="Enable CUDA bfloat16/float16 autocast.")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional cap for quick smoke tests.")
    parser.add_argument("--version", type=str, default="auto", help="Version prefix tag (e.g. v1, v2, auto).")
    args = parser.parse_args()

    config_path = resolve_project_path(args.config, project_root=project_root, prefer_existing_cwd=True)
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    tcfg = cfg["train"]
    epochs = args.epochs if args.epochs is not None else int(tcfg["epochs"])
    batch_size = args.batch_size if args.batch_size is not None else int(tcfg["batch_size"])
    num_workers = args.num_workers if args.num_workers is not None else int(tcfg["num_workers"])

    set_seed(int(tcfg["seed"]))
    device = select_device()
    use_cuda_amp = bool(args.amp and device.type == "cuda")
    amp_dtype = torch.bfloat16 if (use_cuda_amp and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"[Project Root] {project_root}")
    print(f"Using device: {device}" + (f" (AMP={amp_dtype})" if use_cuda_amp else ""))

    mel_stats_path = resolve_project_path(cfg["data"]["mel_stats_path"], project_root=project_root)
    manifest_path = resolve_project_path(cfg["data"]["manifest_path"], project_root=project_root)
    data_root = resolve_project_path(cfg["data"]["data_root"], project_root=project_root)

    mel_stats = json.loads(mel_stats_path.read_text(encoding="utf-8"))
    audio_cfg = AudioConfig(**cfg["audio"])
    mask_cfg = MaskConfig(**cfg["masking"])
    loss_cfg = JEPALossConfig(**cfg["loss"])
    model_cfg = SpeechJEPAConfig(
        n_mels=audio_cfg.n_mels,
        patch_size=audio_cfg.patch_size,
        **cfg["model"],
    )

    dataset = Stage1AudioDataset(
        manifest_path=manifest_path,
        data_root=data_root,
        audio_cfg=audio_cfg,
        mel_mean=mel_stats["mel_mean"],
        mel_std=mel_stats["mel_std"],
        max_duration_sec=float(tcfg["max_crop_sec"]),
    )
    sampler = LanguageTemperatureSampler(
        dataset.records,
        alpha=float(tcfg["temperature_alpha"]),
        num_samples=len(dataset),
        seed=int(tcfg["seed"]),
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=lambda b: collate_stage1(b, audio_cfg, mask_cfg),
    )

    model = SpeechJEPA(model_cfg).to(device)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Dataset clips: {len(dataset)} | Trainable params: {n_trainable / 1e6:.2f}M")

    optimizer = torch.optim.AdamW(
        build_param_groups(model, float(tcfg["weight_decay"])),
        lr=float(tcfg["lr"]),
        betas=(0.9, 0.95),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(use_cuda_amp and amp_dtype == torch.float16))

    steps_per_epoch = max(1, len(loader))
    total_steps = epochs * steps_per_epoch
    if args.max_steps is not None:
        total_steps = min(total_steps, args.max_steps)

    ckpt_base = resolve_project_path(tcfg["checkpoint_dir"], project_root=project_root)
    out_dir = resolve_project_path(tcfg["output_dir"], project_root=project_root)
    version_tag = pick_next_version(
        args.version,
        search_roots=[ckpt_base.parent, out_dir],
        match_suffixes=[ckpt_base.name, "stage1_"],
    )
    ckpt_dir = resolve_versioned_dir(ckpt_base, version_tag)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Version] {version_tag or 'unversioned'} | ckpt_dir={ckpt_dir}")

    history: List[Dict[str, float]] = []
    global_step = 0
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        model.context_encoder.train()
        model.predictor.train()
        epoch_loss = 0.0
        epoch_batches = 0

        for batch in loader:
            if args.max_steps is not None and global_step >= args.max_steps:
                break

            lr = cosine_lr(global_step, total_steps, int(tcfg["warmup_steps"]), float(tcfg["lr"]), float(tcfg["min_lr"]))
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            mel = batch["mel"].to(device, non_blocking=True)
            context_mask = batch["context_mask"].to(device, non_blocking=True)
            target_mask = batch["target_mask"].to(device, non_blocking=True)
            pad_mask = batch["pad_mask"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda_amp):
                outputs = model(mel, context_mask=context_mask, target_mask=target_mask, pad_mask=pad_mask)
            loss, metrics = compute_jepa_loss(outputs, loss_cfg)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                list(model.context_encoder.parameters()) + list(model.predictor.parameters()),
                float(tcfg["grad_clip"]),
            )
            scaler.step(optimizer)
            scaler.update()

            ema_m = cosine_ema(global_step, total_steps, float(tcfg["ema_start"]), float(tcfg["ema_end"]))
            model.update_target_encoder(ema_m)

            global_step += 1
            epoch_loss += metrics["total"]
            epoch_batches += 1

            if global_step == 1 or global_step % int(tcfg["log_every"]) == 0 or global_step == total_steps:
                elapsed = time.time() - t_start
                row = {"step": global_step, "lr": lr, "ema": ema_m, **metrics}
                history.append(row)
                print(
                    f"ep {epoch:02d}/{epochs:02d} | step {global_step:04d}/{total_steps:04d} | "
                    f"loss={metrics['total']:.4f} (pred={metrics['pred']:.4f}, var={metrics['var']:.3f}, "
                    f"cov={metrics['cov']:.3f}, sadl={metrics.get('sadl', 0.0):.3f}) | "
                    f"cos={metrics['cos']:.3f} | std(ctx/tgt)={metrics['ctx_std']:.3f}/{metrics['tgt_std']:.3f} | "
                    f"lr={lr:.2e} | {elapsed:.1f}s"
                )

        if epoch_batches > 0:
            print(f"--- Epoch {epoch:02d} avg loss: {epoch_loss / epoch_batches:.4f} ---")

        meta = {
            "version": version_tag,
            "epoch": epoch,
            "global_step": global_step,
            "config": cfg,
            "mel_stats": mel_stats,
        }
        latest_path = save_checkpoint(ckpt_dir / apply_version_prefix("latest.safetensors", version_tag), model.state_dict(), meta)
        if epoch % int(tcfg["save_every_epochs"]) == 0 or epoch == epochs:
            save_checkpoint(ckpt_dir / apply_version_prefix(f"epoch_{epoch:02d}.safetensors", version_tag), model.state_dict(), meta)

        if args.max_steps is not None and global_step >= args.max_steps:
            break

    curve_path = out_dir / apply_version_prefix("stage1_training_curve.png", version_tag)
    hist_path = out_dir / apply_version_prefix("stage1_history.json", version_tag)
    save_training_curves(history, curve_path)
    hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Saved checkpoint to {latest_path} and curve to {curve_path}")


if __name__ == "__main__":
    main()
