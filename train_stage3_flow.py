"""Stage 3 (V4) training script: Two-phase PriorNet warmup/freeze + OT-CFM v-prediction + EMA."""

import argparse
import copy
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.audio_frontend import AudioConfig
from data.dataset import LanguageTemperatureSampler, Stage1AudioDataset, collate_stage1, load_manifest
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
    """Linear warmup followed by cosine decay down to min_lr."""
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = min(max(float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)), 0.0), 1.0)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def split_train_val_records(
    all_records: List[Dict[str, Any]],
    val_size: int = 120,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Deterministically split dataset into disjoint train and multi-language validation subsets."""
    total = len(all_records)
    if total <= 10:
        return list(all_records), list(all_records)
    target_val = min(val_size, max(8, total // 25))
    rng = random.Random(seed)
    mid_indices = [i for i, r in enumerate(all_records) if 1.5 <= float(r.get("duration", 0.0)) <= 8.5]
    pool = mid_indices if len(mid_indices) >= target_val else list(range(total))
    val_idx_set = set(rng.sample(pool, target_val))
    train_recs = [r for i, r in enumerate(all_records) if i not in val_idx_set]
    val_recs = [r for i, r in enumerate(all_records) if i in val_idx_set]
    return train_recs, val_recs


@torch.no_grad()
def evaluate_prior_and_residual_std(
    flow: FlowDecoder,
    jepa: SpeechJEPA,
    val_loader: DataLoader,
    patch_size: int,
    device: torch.device,
) -> Tuple[float, float]:
    """Evaluate validation MelPriorNet L1 and true residual std(x1 - mu_mel) across val clips."""
    flow.prior_net.eval()
    total_abs = 0.0
    total_elems = 0
    res_chunks: List[torch.Tensor] = []

    for batch in val_loader:
        mel = batch["mel"].to(device)
        pad_mask = batch["pad_mask"].to(device)
        mel_valid_mask = pad_mask.repeat_interleave(patch_size, dim=1)
        z_jepa = jepa.extract_target_latents(mel, pad_mask=pad_mask)
        mu_mel = flow.prior_net(z_jepa, target_frames=mel.size(1))
        diff = (mel - mu_mel)[mel_valid_mask].float()
        total_abs += float(diff.abs().sum().item())
        total_elems += int(diff.numel())
        res_chunks.append(diff.cpu())

    val_l1 = total_abs / float(max(1, total_elems))
    res_all = torch.cat(res_chunks, dim=0) if res_chunks else torch.zeros(1)
    res_std = float(res_all.std(unbiased=False).item())
    return val_l1, res_std


def freeze_prior_net(flow: FlowDecoder) -> None:
    """Strictly lock MelPriorNet in eval mode with zero gradients for Phase 2."""
    flow.prior_net.eval()
    for p in flow.prior_net.parameters():
        p.requires_grad_(False)


def run_prior_warmup(
    flow: FlowDecoder,
    jepa: SpeechJEPA,
    train_loader: DataLoader,
    val_loader: DataLoader,
    patch_size: int,
    device: torch.device,
    use_cuda_amp: bool,
    amp_dtype: torch.dtype,
    warmup_steps: int,
    eval_every: int,
    patience: int,
    prior_lr: float,
) -> Tuple[List[Dict[str, float]], float]:
    """Phase 1: Train MelPriorNet with val-L1 early stopping, freeze it, and calibrate prior_sigma."""
    history: List[Dict[str, float]] = []
    if warmup_steps <= 0:
        freeze_prior_net(flow)
        val_l1, res_std = evaluate_prior_and_residual_std(flow, jepa, val_loader, patch_size, device)
        cal_sigma = float(min(0.60, max(0.35, 2.0 * res_std)))
        print(f"[Phase 1 Skipped] PriorNet val_L1={val_l1:.4f} | res_std={res_std:.4f} -> prior_sigma={cal_sigma:.4f}")
        return history, cal_sigma

    opt_p = torch.optim.AdamW(flow.prior_net.parameters(), lr=prior_lr, weight_decay=0.01, betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler("cuda", enabled=(use_cuda_amp and amp_dtype == torch.float16))
    best_val_l1 = float("inf")
    best_prior_state = copy.deepcopy(flow.prior_net.state_dict())
    no_improve = 0
    step = 0
    running_train = 0.0
    running_cnt = 0
    t0 = time.time()

    print(f"=== Phase 1: MelPriorNet Warmup (max_steps={warmup_steps}, eval_every={eval_every}, patience={patience}) ===")
    while step < warmup_steps:
        for batch in train_loader:
            if step >= warmup_steps:
                break
            flow.prior_net.train()
            mel = batch["mel"].to(device, non_blocking=True)
            pad_mask = batch["pad_mask"].to(device, non_blocking=True)
            mel_valid_mask = pad_mask.repeat_interleave(patch_size, dim=1)
            with torch.no_grad():
                z_jepa = jepa.extract_target_latents(mel, pad_mask=pad_mask)

            opt_p.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda_amp):
                loss, _ = flow.compute_prior_loss(mel, z_jepa, mel_valid_mask)
            scaler.scale(loss).backward()
            scaler.unscale_(opt_p)
            torch.nn.utils.clip_grad_norm_(flow.prior_net.parameters(), 1.0)
            scaler.step(opt_p)
            scaler.update()

            step += 1
            running_train += float(loss.item())
            running_cnt += 1

            if step == 1 or step % eval_every == 0 or step == warmup_steps:
                train_avg = running_train / float(max(1, running_cnt))
                running_train, running_cnt = 0.0, 0
                val_l1, res_std = evaluate_prior_and_residual_std(flow, jepa, val_loader, patch_size, device)
                improved = val_l1 < (best_val_l1 - 1e-4)
                if improved:
                    best_val_l1 = val_l1
                    best_prior_state = copy.deepcopy(flow.prior_net.state_dict())
                    no_improve = 0
                else:
                    no_improve += 1
                history.append({"step": step, "train_l1": train_avg, "val_l1": val_l1, "res_std": res_std})
                print(
                    f"[Phase 1 Prior] step {step:04d}/{warmup_steps:04d} | train_L1={train_avg:.4f} | "
                    f"val_L1={val_l1:.4f} (best={best_val_l1:.4f}) | res_std={res_std:.4f} | {time.time() - t0:.1f}s"
                )
                if no_improve >= patience and step >= eval_every:
                    print(f"[Phase 1 Early-Stop] Val L1 stopped improving for {patience} checks at step {step}.")
                    break
        if no_improve >= patience and step >= eval_every:
            break

    flow.prior_net.load_state_dict(best_prior_state)
    freeze_prior_net(flow)
    final_val_l1, final_res_std = evaluate_prior_and_residual_std(flow, jepa, val_loader, patch_size, device)
    calibrated_sigma = float(min(0.45, max(0.30, 1.6 * final_res_std)))
    print(
        f"[Phase 1 Complete & Frozen] best val_L1={final_val_l1:.4f} | res_std={final_res_std:.4f} -> "
        f"calibrated prior_sigma={calibrated_sigma:.4f}"
    )
    return history, calibrated_sigma


@torch.no_grad()
def update_ema_model(
    ema_model: FlowDecoder,
    model: FlowDecoder,
    decay: float,
    step: Optional[int] = None,
) -> None:
    """Update EMA parameters with standard diffusion/FM warmup so early EMA never lags at random init."""
    eff_decay = min(decay, float(1 + step) / float(10 + step)) if step is not None else decay
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(eff_decay).add_(p.data, alpha=1.0 - eff_decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.data.copy_(b.data)


@torch.no_grad()
def evaluate_flow_ema(
    ema_model: FlowDecoder,
    jepa: SpeechJEPA,
    val_loader: DataLoader,
    patch_size: int,
    device: torch.device,
    infer_steps: int,
    cfg_scale: float,
    max_recon_batches: int = 2,
) -> Tuple[float, float]:
    """Measure validation OT-CFM velocity loss and Sway-Midpoint reconstruction Mel L1 on EMA weights."""
    ema_model.eval()
    v_losses: List[float] = []
    mel_abs = 0.0
    mel_elems = 0

    for b_idx, batch in enumerate(val_loader):
        mel = batch["mel"].to(device)
        pad_mask = batch["pad_mask"].to(device)
        mel_valid_mask = pad_mask.repeat_interleave(patch_size, dim=1)
        z_jepa = jepa.extract_target_latents(mel, pad_mask=pad_mask)
        v_loss, _ = ema_model.compute_flow_loss(x1=mel, z_jepa=z_jepa, mel_valid_mask=mel_valid_mask)
        v_losses.append(float(v_loss.item()))

        if b_idx < max_recon_batches:
            mel_hat = ema_model.sample(
                z_jepa=z_jepa,
                mel_valid_mask=mel_valid_mask,
                steps=infer_steps,
                cfg_scale=cfg_scale,
                seed=42 + b_idx,
                sway_s=-1.0,
                solver="midpoint",
            )
            diff = (mel_hat - mel)[mel_valid_mask].float().abs()
            mel_abs += float(diff.sum().item())
            mel_elems += int(diff.numel())

    mean_v = sum(v_losses) / float(max(1, len(v_losses)))
    mean_mel = mel_abs / float(max(1, mel_elems))
    return mean_v, mean_mel


def save_flow_curve(
    phase1_hist: List[Dict[str, float]],
    phase2_hist: List[Dict[str, float]],
    out_path: Path,
) -> None:
    """Save Phase 1 PriorNet warmup and Phase 2 OT-CFM training/val curves."""
    if not phase1_hist and not phase2_hist:
        return
    plt.rcParams["font.sans-serif"] = ["PingFang SC", "Hiragino Sans GB", "STHeiti", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    n_panels = 2 if phase1_hist else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(6.2 * n_panels, 4.2), dpi=150)
    if n_panels == 1:
        axes = [axes]

    ax_idx = 0
    if phase1_hist:
        ax1 = axes[ax_idx]
        p1_steps = [h["step"] for h in phase1_hist]
        ax1.plot(p1_steps, [h["train_l1"] for h in phase1_hist], color="#2563EB", label="Train Prior L1")
        ax1.plot(p1_steps, [h["val_l1"] for h in phase1_hist], color="#10B981", marker="o", markersize=3, label="Val Prior L1")
        ax1.set_title("Phase 1: PriorNet Warmup (L1)")
        ax1.set_xlabel("Warmup Step")
        ax1.set_ylabel("Mel L1")
        ax1.legend()
        ax1.grid(alpha=0.25)
        ax_idx += 1

    if phase2_hist:
        ax2 = axes[ax_idx]
        train_pts = [h for h in phase2_hist if "v_loss" in h]
        val_pts = [h for h in phase2_hist if "val_v_loss" in h]
        if train_pts:
            ax2.plot([h["step"] for h in train_pts], [h["v_loss"] for h in train_pts], color="#2563EB", linewidth=1.4, label="Train v-Loss")
        if val_pts:
            ax2.plot([h["step"] for h in val_pts], [h["val_v_loss"] for h in val_pts], color="#EF4444", marker="s", markersize=3.5, label="Val EMA v-Loss")
            ax2.plot([h["step"] for h in val_pts], [h["val_mel_l1"] for h in val_pts], color="#10B981", marker="o", markersize=3.5, label="Val Sway16 Mel L1")
        ax2.set_title("Phase 2: OT-CFM v-Prediction + EMA")
        ax2.set_xlabel("Flow Step")
        ax2.set_ylabel("Loss / L1")
        ax2.legend()
        ax2.grid(alpha=0.25)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def build_flow_metadata(
    version_tag: str,
    stage1_ckpt_path: Path,
    global_step: int,
    cfg: Dict[str, Any],
    mel_stats: Dict[str, Any],
    flow_cfg: FlowDecoderConfig,
    val_v_loss: Optional[float] = None,
    val_mel_l1: Optional[float] = None,
) -> Dict[str, Any]:
    """Build complete checkpoint metadata with calibrated flow parameters."""
    cfg_copy = copy.deepcopy(cfg)
    cfg_copy["flow"]["prior_sigma"] = float(flow_cfg.prior_sigma)
    cfg_copy["flow"]["infer_sigma"] = float(flow_cfg.infer_sigma)
    meta: Dict[str, Any] = {
        "version": version_tag,
        "stage1_ckpt": str(stage1_ckpt_path),
        "global_step": global_step,
        "config": cfg_copy,
        "mel_stats": mel_stats,
        "flow_config": flow_cfg.__dict__,
    }
    if val_v_loss is not None:
        meta["val_v_loss"] = float(val_v_loss)
    if val_mel_l1 is not None:
        meta["val_mel_l1"] = float(val_mel_l1)
    return meta


def main() -> None:
    project_root = find_project_root(Path(__file__))
    parser = argparse.ArgumentParser(description="Train Stage 3 V4 OT-CFM FlowDecoder with Prior warmup and EMA.")
    parser.add_argument("--config", type=str, default="configs/stage3_flow.yaml")
    parser.add_argument("--stage1-ckpt", type=str, default=None)
    parser.add_argument("--prior-ckpt", type=str, default=None, help="Optional pre-trained PriorNet ckpt to freeze immediately.")
    parser.add_argument("--prior-warmup-steps", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--version", type=str, default="auto", help="Version prefix tag (e.g. v4, auto).")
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

    s1_model_cfg = SpeechJEPAConfig(n_mels=acfg.n_mels, patch_size=acfg.patch_size, **s1_cfg["model"])
    jepa = SpeechJEPA(s1_model_cfg).to(device)
    jepa.load_state_dict(s1_state)
    jepa.eval()
    for p in jepa.parameters():
        p.requires_grad_(False)

    manifest_path = resolve_project_path(cfg["data"]["manifest_path"], project_root)
    data_root = resolve_project_path(cfg["data"]["data_root"], project_root)
    all_records = load_manifest(manifest_path)
    train_records, val_records = split_train_val_records(all_records, val_size=120, seed=seed)

    train_dataset = Stage1AudioDataset(
        manifest_path=manifest_path,
        data_root=data_root,
        audio_cfg=acfg,
        mel_mean=mel_stats["mel_mean"],
        mel_std=mel_stats["mel_std"],
        max_duration_sec=float(fcfg["max_crop_sec"]),
        records=train_records,
    )
    val_dataset = Stage1AudioDataset(
        manifest_path=manifest_path,
        data_root=data_root,
        audio_cfg=acfg,
        mel_mean=mel_stats["mel_mean"],
        mel_std=mel_stats["mel_std"],
        max_duration_sec=float(fcfg["max_crop_sec"]),
        records=val_records,
    )
    sampler = LanguageTemperatureSampler(
        train_dataset.records,
        alpha=float(fcfg["temperature_alpha"]),
        num_samples=len(train_dataset),
        seed=seed,
    )
    dummy_mask_cfg = MaskConfig()
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=lambda b: collate_stage1(b, acfg, dummy_mask_cfg),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=min(batch_size, 16),
        shuffle=False,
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
        prior_dim=int(fcfg.get("prior_dim", fcfg["dim"])),
        prior_layers=int(fcfg.get("prior_layers", 6)),
        prior_dropout=float(fcfg.get("prior_dropout", 0.10)),
        sigma_min=float(fcfg["sigma_min"]),
        prior_sigma=float(fcfg.get("prior_sigma", 0.50)),
        infer_sigma=float(fcfg.get("infer_sigma", fcfg.get("prior_sigma", 0.50))),
        sway_s=float(fcfg["sway_s"]) if fcfg.get("sway_s") is not None else None,
        solver=str(fcfg.get("solver", "midpoint")),
        spectral_loss_weight=float(fcfg.get("spectral_loss_weight", 0.0)),
        prompt_prob=float(fcfg["prompt_prob"]),
        min_prompt_ratio=float(fcfg["min_prompt_ratio"]),
        max_prompt_ratio=float(fcfg["max_prompt_ratio"]),
        cfg_drop_prob=float(fcfg["cfg_drop_prob"]),
    )
    flow = FlowDecoder(flow_cfg).to(device)
    print(
        f"Train clips: {len(train_dataset)} | Val clips: {len(val_dataset)} | "
        f"FlowDecoder params: {sum(p.numel() for p in flow.parameters()) / 1e6:.2f}M"
    )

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

    # Phase 1: PriorNet warmup or external prior loading -> freeze -> auto-calibrate prior_sigma
    if args.prior_ckpt:
        p_state, _ = load_checkpoint(resolve_project_path(args.prior_ckpt, project_root, True), device="cpu")
        prior_sub = {k[len("prior_net.") :]: v for k, v in p_state.items() if k.startswith("prior_net.")}
        flow.prior_net.load_state_dict(prior_sub or p_state)
        warmup_steps = 0
    else:
        warmup_steps = args.prior_warmup_steps if args.prior_warmup_steps is not None else int(fcfg.get("prior_warmup_steps", 600))

    phase1_hist, calibrated_sigma = run_prior_warmup(
        flow=flow,
        jepa=jepa,
        train_loader=train_loader,
        val_loader=val_loader,
        patch_size=acfg.patch_size,
        device=device,
        use_cuda_amp=use_cuda_amp,
        amp_dtype=amp_dtype,
        warmup_steps=warmup_steps,
        eval_every=int(fcfg.get("prior_eval_every", 150)),
        patience=int(fcfg.get("prior_patience", 2)),
        prior_lr=float(fcfg.get("prior_lr", 5.0e-4)),
    )
    flow_cfg.prior_sigma = calibrated_sigma
    flow_cfg.infer_sigma = round(0.45 * calibrated_sigma, 4)
    flow.cfg.prior_sigma = calibrated_sigma
    flow.cfg.infer_sigma = flow_cfg.infer_sigma

    # Phase 2: OT-CFM v-prediction training with frozen PriorNet & EMA weights
    flow_params = [p for n, p in flow.named_parameters() if not n.startswith("prior_net.") and p.requires_grad]
    optimizer = torch.optim.AdamW(
        flow_params,
        lr=float(fcfg["lr"]),
        weight_decay=float(fcfg["weight_decay"]),
        betas=(0.9, 0.95),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(use_cuda_amp and amp_dtype == torch.float16))
    ema_model = copy.deepcopy(flow).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    ema_decay = float(fcfg.get("ema_decay", 0.9995))

    cfg_max_steps = fcfg.get("max_steps")
    total_steps = epochs * max(1, len(train_loader))
    if args.max_steps is not None:
        total_steps = args.max_steps
    elif cfg_max_steps is not None:
        total_steps = min(total_steps, int(cfg_max_steps))

    eval_every = int(fcfg.get("eval_every_steps", 1000))
    save_every = int(fcfg.get("save_every_steps", 2000))
    log_every = int(fcfg["log_every"])
    infer_steps = int(fcfg.get("infer_steps", 16))
    eval_cfg_scale = float(fcfg.get("cfg_scale", 1.3))

    phase2_hist: List[Dict[str, float]] = []
    best_val_v = float("inf")
    global_step = 0
    t_start = time.time()

    print(
        f"=== Phase 2: OT-CFM v-Prediction Training (total_steps={total_steps}, "
        f"prior_sigma={calibrated_sigma:.4f}, infer_sigma={flow_cfg.infer_sigma:.4f}, ema={ema_decay}) ==="
    )
    for epoch in range(1, epochs + 1):
        if global_step >= total_steps:
            break
        flow.train()
        freeze_prior_net(flow)  # Keep PriorNet dropout OFF strictly!
        ep_loss = 0.0
        ep_batches = 0

        for batch in train_loader:
            if global_step >= total_steps:
                break

            lr = cosine_lr(global_step, total_steps, int(fcfg["warmup_steps"]), float(fcfg["lr"]), float(fcfg["min_lr"]))
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            mel = batch["mel"].to(device, non_blocking=True)
            pad_mask = batch["pad_mask"].to(device, non_blocking=True)
            mel_valid_mask = pad_mask.repeat_interleave(acfg.patch_size, dim=1)

            with torch.no_grad():
                z_jepa = jepa.extract_target_latents(mel, pad_mask=pad_mask)
                mu_mel = flow.prior_net(z_jepa, target_frames=mel.size(1))

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda_amp):
                loss, metrics = flow.compute_flow_loss(x1=mel, z_jepa=z_jepa, mel_valid_mask=mel_valid_mask, mu_mel=mu_mel)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(flow_params, float(fcfg["grad_clip"]))
            scaler.step(optimizer)
            scaler.update()

            global_step += 1
            update_ema_model(ema_model, flow, ema_decay, step=global_step)
            loss_val = float(loss.item())
            ep_loss += loss_val
            ep_batches += 1

            if global_step == 1 or global_step % log_every == 0 or global_step == total_steps:
                phase2_hist.append({"step": global_step, "lr": lr, **metrics})
                print(
                    f"ep {epoch:02d} | step {global_step:05d}/{total_steps:05d} | "
                    f"v_loss={loss_val:.4f} (l1={metrics['v_l1']:.4f}, mse={metrics['v_mse']:.4f}) | "
                    f"lr={lr:.2e} | {time.time() - t_start:.1f}s"
                )

            if global_step % eval_every == 0 or global_step == total_steps:
                val_v, val_mel_l1 = evaluate_flow_ema(
                    ema_model=ema_model,
                    jepa=jepa,
                    val_loader=val_loader,
                    patch_size=acfg.patch_size,
                    device=device,
                    infer_steps=infer_steps,
                    cfg_scale=1.0,  # Track unconditional/pure reconstruction baseline accurately
                )
                phase2_hist.append({"step": global_step, "val_v_loss": val_v, "val_mel_l1": val_mel_l1})
                print(
                    f"[Val EMA @ {global_step:05d}] val_v_loss={val_v:.4f} | "
                    f"sway{infer_steps}_mel_L1={val_mel_l1:.4f} (best_v={best_val_v:.4f})"
                )
                meta = build_flow_metadata(version_tag, stage1_ckpt_path, global_step, cfg, mel_stats, flow_cfg, val_v, val_mel_l1)
                if val_v < best_val_v:
                    best_val_v = val_v
                    best_path = save_checkpoint(ckpt_dir / apply_version_prefix("best_ema.safetensors", version_tag), ema_model.state_dict(), meta)
                    print(f"Saved new best EMA checkpoint -> {best_path}")

            if global_step % save_every == 0:
                meta = build_flow_metadata(version_tag, stage1_ckpt_path, global_step, cfg, mel_stats, flow_cfg)
                save_checkpoint(ckpt_dir / apply_version_prefix(f"step_{global_step:06d}.safetensors", version_tag), ema_model.state_dict(), meta)

        if ep_batches > 0:
            print(f"--- Epoch {epoch:02d} avg v_loss={ep_loss / ep_batches:.4f} ---")

    final_meta = build_flow_metadata(version_tag, stage1_ckpt_path, global_step, cfg, mel_stats, flow_cfg)
    latest_path = save_checkpoint(ckpt_dir / apply_version_prefix("latest.safetensors", version_tag), ema_model.state_dict(), final_meta)
    curve_path = out_dir / apply_version_prefix("stage3_flow_curve.png", version_tag)
    save_flow_curve(phase1_hist, phase2_hist, curve_path)
    print(f"Saved final EMA Flow checkpoint to {latest_path} and curve to {curve_path}")


if __name__ == "__main__":
    main()
