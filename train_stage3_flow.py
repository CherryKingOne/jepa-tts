"""Stage 3 training script: Conditional Flow Matching decoder conditioned on frozen Speech-JEPA."""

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
    find_latest_version_ckpt,
    find_project_root,
    pick_next_version,
    resolve_project_path,
    resolve_versioned_dir,
)
from models.blocks import select_device
from models.checkpoint import load_checkpoint, save_checkpoint
from models.flow_decoder import FlowDecoder, FlowDecoderConfig
from models.speech_jepa import SpeechJEPA, SpeechJEPAConfig


def cosine_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = min(max(float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)), 0.0), 1.0)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def save_flow_curve(history: List[Dict[str, float]], out_path: Path) -> None:
    if not history:
        return
    plt.rcParams["font.sans-serif"] = ["PingFang SC", "Hiragino Sans GB", "STHeiti", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    steps = [h["step"] for h in history]
    cfm_losses = [h["cfm_loss"] for h in history]
    prior_losses = [h["prior_loss"] for h in history]
    recon_losses = [h.get("recon_loss", 0.0) for h in history]
    sharp_losses = [h.get("sharp_loss", 0.0) for h in history]
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    ax.plot(steps, cfm_losses, color="#2563EB", linewidth=1.6, label="CFM x1 MSE")
    ax.plot(steps, prior_losses, color="#10B981", linewidth=1.6, label="PriorNet Mel L1")
    ax.plot(steps, recon_losses, color="#F59E0B", linewidth=1.5, label="Flow x1 L1")
    ax.plot(steps, sharp_losses, color="#EF4444", linewidth=1.3, label="Sharpness Diff L1")
    ax.set_title("Stage 3 Prior-Guided Flow Matching 损失曲线")
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(alpha=0.25)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    project_root = find_project_root(Path(__file__))
    parser = argparse.ArgumentParser(description="Train Stage 3 Flow Matching decoder.")
    parser.add_argument("--config", type=str, default="configs/stage3_flow.yaml")
    parser.add_argument("--stage1-ckpt", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--version", type=str, default="auto", help="Version prefix tag (e.g. v2, v3, auto).")
    args = parser.parse_args()

    cfg = yaml.safe_load(resolve_project_path(args.config, project_root, prefer_existing_cwd=True).read_text(encoding="utf-8"))
    fcfg = cfg["flow"]
    acfg = AudioConfig(**cfg["audio"])

    epochs = args.epochs if args.epochs is not None else int(fcfg["epochs"])
    batch_size = args.batch_size if args.batch_size is not None else int(fcfg["batch_size"])
    num_workers = args.num_workers if args.num_workers is not None else int(fcfg["num_workers"])
    seed = int(fcfg["seed"])

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = select_device()
    use_cuda_amp = bool(args.amp and device.type == "cuda")
    amp_dtype = torch.bfloat16 if (use_cuda_amp and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"[Project Root] {project_root} | device={device}" + (f" (AMP={amp_dtype})" if use_cuda_amp else ""))

    # Load frozen Stage 1 Speech-JEPA Target Encoder
    if args.stage1_ckpt:
        stage1_ckpt_path = resolve_project_path(args.stage1_ckpt, project_root=project_root, prefer_existing_cwd=True)
    else:
        stage1_ckpt_path, s1_tag = find_latest_version_ckpt(
            resolve_project_path(fcfg["stage1_ckpt"], project_root=project_root),
            requested_version="auto",
        )
        print(f"Auto-selected Stage 1 checkpoint: {stage1_ckpt_path} ({s1_tag or 'unversioned'})")
    s1_state, s1_meta = load_checkpoint(stage1_ckpt_path, device="cpu")
    s1_cfg = s1_meta["config"]
    acfg.patch_size = int(s1_cfg["audio"]["patch_size"])
    cfg["audio"]["patch_size"] = acfg.patch_size
    mel_stats = s1_meta["mel_stats"]
    s1_model_cfg = SpeechJEPAConfig(
        n_mels=acfg.n_mels,
        patch_size=acfg.patch_size,
        **s1_cfg["model"],
    )
    jepa = SpeechJEPA(s1_model_cfg).to(device)
    jepa.load_state_dict(s1_state)
    jepa.eval()
    for p in jepa.parameters():
        p.requires_grad_(False)

    dataset = Stage1AudioDataset(
        manifest_path=resolve_project_path(cfg["data"]["manifest_path"], project_root),
        data_root=resolve_project_path(cfg["data"]["data_root"], project_root),
        audio_cfg=acfg,
        mel_mean=mel_stats["mel_mean"],
        mel_std=mel_stats["mel_std"],
        max_duration_sec=float(fcfg["max_crop_sec"]),
    )
    sampler = LanguageTemperatureSampler(
        dataset.records,
        alpha=float(fcfg["temperature_alpha"]),
        num_samples=len(dataset),
        seed=seed,
    )
    dummy_mask_cfg = MaskConfig()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=lambda b: collate_stage1(b, acfg, dummy_mask_cfg),
    )

    flow_cfg = FlowDecoderConfig(
        n_mels=acfg.n_mels,
        patch_size=acfg.patch_size,
        jepa_dim=s1_model_cfg.dim,
        dim=int(fcfg["dim"]),
        num_heads=int(fcfg["num_heads"]),
        num_layers=int(fcfg["num_layers"]),
        mlp_ratio=float(fcfg["mlp_ratio"]),
        dropout=float(fcfg["dropout"]),
        sigma_min=float(fcfg["sigma_min"]),
        prior_sigma=float(fcfg.get("prior_sigma", 0.15)),
        infer_sigma=float(fcfg.get("infer_sigma", 0.0)),
        prior_loss_weight=float(fcfg.get("prior_loss_weight", 1.0)),
        recon_loss_weight=float(fcfg.get("recon_loss_weight", 0.5)),
        prompt_prob=float(fcfg["prompt_prob"]),
        min_prompt_ratio=float(fcfg["min_prompt_ratio"]),
        max_prompt_ratio=float(fcfg["max_prompt_ratio"]),
        cfg_drop_prob=float(fcfg["cfg_drop_prob"]),
    )
    flow = FlowDecoder(flow_cfg).to(device)
    print(f"Dataset clips: {len(dataset)} | FlowDecoder params: {sum(p.numel() for p in flow.parameters()) / 1e6:.2f}M")

    optimizer = torch.optim.AdamW(flow.parameters(), lr=float(fcfg["lr"]), weight_decay=float(fcfg["weight_decay"]), betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler("cuda", enabled=(use_cuda_amp and amp_dtype == torch.float16))

    steps_per_epoch = max(1, len(loader))
    total_steps = epochs * steps_per_epoch
    if args.max_steps is not None:
        total_steps = min(total_steps, args.max_steps)

    ckpt_base = resolve_project_path(fcfg["checkpoint_dir"], project_root)
    out_dir = resolve_project_path(fcfg["output_dir"], project_root)
    version_tag = pick_next_version(
        args.version,
        search_roots=[ckpt_base.parent, out_dir],
        match_suffixes=[ckpt_base.name, "stage3_flow_"],
    )
    ckpt_dir = resolve_versioned_dir(ckpt_base, version_tag)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Version] {version_tag or 'unversioned'} | ckpt_dir={ckpt_dir}")

    history: List[Dict[str, float]] = []
    global_step = 0
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        flow.train()
        ep_loss = 0.0
        ep_cfm = 0.0
        ep_prior = 0.0
        ep_sharp = 0.0
        ep_batches = 0

        for batch in loader:
            if args.max_steps is not None and global_step >= args.max_steps:
                break

            lr = cosine_lr(global_step, total_steps, int(fcfg["warmup_steps"]), float(fcfg["lr"]), float(fcfg["min_lr"]))
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            mel = batch["mel"].to(device, non_blocking=True)          # [B, T_mel, n_mels]
            pad_mask = batch["pad_mask"].to(device, non_blocking=True)  # [B, N]
            mel_valid_mask = pad_mask.repeat_interleave(acfg.patch_size, dim=1)  # [B, T_mel]

            with torch.no_grad():
                z_jepa = jepa.extract_target_latents(mel, pad_mask=pad_mask)  # [B, N, jepa_dim]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda_amp):
                loss, metrics = flow.compute_loss(x1=mel, z_jepa=z_jepa, mel_valid_mask=mel_valid_mask)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(flow.parameters(), float(fcfg["grad_clip"]))
            scaler.step(optimizer)
            scaler.update()

            global_step += 1
            loss_val = float(loss.item())
            ep_loss += loss_val
            ep_cfm += metrics["cfm_loss"]
            ep_prior += metrics["prior_loss"]
            ep_sharp += metrics.get("sharp_loss", 0.0)
            ep_batches += 1

            if global_step == 1 or global_step % int(fcfg["log_every"]) == 0 or global_step == total_steps:
                history.append(
                    {
                        "step": global_step,
                        "lr": lr,
                        "loss": loss_val,
                        "cfm_loss": metrics["cfm_loss"],
                        "prior_loss": metrics["prior_loss"],
                        "recon_loss": metrics["recon_loss"],
                        "sharp_loss": metrics.get("sharp_loss", 0.0),
                    }
                )
                print(
                    f"ep {epoch:02d}/{epochs:02d} | step {global_step:04d}/{total_steps:04d} | "
                    f"total={loss_val:.4f} (mse={metrics['cfm_loss']:.4f}, prior={metrics['prior_loss']:.4f}, "
                    f"l1={metrics['recon_loss']:.4f}, sharp={metrics.get('sharp_loss', 0.0):.4f}) | "
                    f"lr={lr:.2e} | {time.time() - t_start:.1f}s"
                )

        if ep_batches > 0:
            print(
                f"--- Epoch {epoch:02d} avg total={ep_loss / ep_batches:.4f} "
                f"(mse={ep_cfm / ep_batches:.4f}, prior={ep_prior / ep_batches:.4f}, sharp={ep_sharp / ep_batches:.4f}) ---"
            )

        meta = {
            "version": version_tag,
            "stage1_ckpt": str(stage1_ckpt_path),
            "epoch": epoch,
            "global_step": global_step,
            "config": cfg,
            "mel_stats": mel_stats,
            "flow_config": flow_cfg.__dict__,
        }
        latest_path = save_checkpoint(ckpt_dir / apply_version_prefix("latest.safetensors", version_tag), flow.state_dict(), meta)
        if epoch % int(fcfg["save_every_epochs"]) == 0 or epoch == epochs:
            save_checkpoint(ckpt_dir / apply_version_prefix(f"epoch_{epoch:02d}.safetensors", version_tag), flow.state_dict(), meta)

        if args.max_steps is not None and global_step >= args.max_steps:
            break

    curve_path = out_dir / apply_version_prefix("stage3_flow_curve.png", version_tag)
    save_flow_curve(history, curve_path)
    print(f"Saved Flow checkpoint to {latest_path} and curve to {curve_path}")


if __name__ == "__main__":
    main()
