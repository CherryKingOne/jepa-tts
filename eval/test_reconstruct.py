"""Milestone 2 verification: bypass text and test Z_jepa -> Flow Matching -> Vocos reconstruction."""

import argparse
from collections import defaultdict
from pathlib import Path
import sys
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.audio_frontend import AudioConfig, AudioFrontend
from data.dataset import load_manifest
from data.paths import (
    apply_version_prefix,
    find_latest_version_ckpt,
    find_project_root,
    normalize_version_tag,
    resolve_project_path,
    resolve_versioned_dir,
)
from models.blocks import select_device
from models.checkpoint import load_checkpoint
from models.flow_decoder import FlowDecoder, FlowDecoderConfig
from models.speech_jepa import SpeechJEPA, SpeechJEPAConfig
from models.vocoder import Vocos, download_pretrained_vocos_24khz, load_vocos_checkpoint, mel_to_wav_griffin_lim


def decode_mel_to_wav(
    mel_norm: torch.Tensor,
    vocos: Optional[Vocos],
    audio_cfg: AudioConfig,
    mel_mean: float,
    mel_std: float,
) -> np.ndarray:
    """Convert normalized Log-Mel [1, T_mel, n_mels] to clipped float32 audio waveform."""
    if vocos is not None:
        wav = vocos(mel_norm, is_normalized=True)
    else:
        mel_raw = mel_norm * mel_std + mel_mean
        wav = mel_to_wav_griffin_lim(mel_raw, audio_cfg)
    arr = wav.squeeze(0).detach().cpu().numpy()
    return np.clip(arr, -1.0, 1.0).astype(np.float32)


def spectral_sharpness(mel_norm: torch.Tensor) -> float:
    """Measure average adjacent frequency-bin contrast to detect over-smoothing."""
    return float((mel_norm[:, :, 1:] - mel_norm[:, :, :-1]).abs().mean().item())


def compute_raw_wav_mel_l1(wav_ref: torch.Tensor, wav_hat: np.ndarray, frontend: AudioFrontend) -> float:
    """Measure true waveform roundtrip raw Log-Mel L1 against original audio on shared length."""
    hat_t = torch.from_numpy(wav_hat).float()
    n = min(wav_ref.numel(), hat_t.numel())
    mel_ref = frontend.waveform_to_mel(wav_ref.view(-1)[:n], apply_norm=False)
    mel_hat = frontend.waveform_to_mel(hat_t[:n], apply_norm=False)
    mt = min(mel_ref.size(0), mel_hat.size(0))
    return float(F.l1_loss(mel_hat[:mt], mel_ref[:mt]).item())


def save_mel_comparison_plot(
    mel_gt: torch.Tensor,
    mel_prior: torch.Tensor,
    mel_pure: torch.Tensor,
    mel_prompt: torch.Tensor,
    sample_id: str,
    out_path: Path,
    flow_label: str = "OT-CFM Flow",
) -> None:
    """Save 4-panel side-by-side Mel spectrogram comparison image."""
    plt.rcParams["font.sans-serif"] = ["PingFang SC", "Hiragino Sans GB", "STHeiti", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    gt = mel_gt.squeeze(0).cpu().numpy().T
    prior = mel_prior.squeeze(0).cpu().numpy().T
    pure = mel_pure.squeeze(0).cpu().numpy().T
    prm = mel_prompt.squeeze(0).cpu().numpy().T
    vmin, vmax = float(gt.min()), float(gt.max())

    fig, axes = plt.subplots(4, 1, figsize=(12, 10), dpi=150)
    titles = [
        f"1. 真实原声 Log-Mel ({sample_id})",
        "2a. MelPriorNet 粗轮廓预测 (无 Flow 精修)",
        f"2. 纯 Z_jepa (无声学 Prompt) -> {flow_label} 重建 Mel",
        f"3. Z_jepa + 1.5s 声学参考 Prompt -> {flow_label} 重建 Mel",
    ]
    for ax, mat, title in zip(axes, [gt, prior, pure, prm], titles):
        ax.imshow(mat, aspect="auto", origin="lower", cmap="magma", vmin=vmin, vmax=vmax)
        ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold")
        ax.set_ylabel("Mel")
    axes[-1].set_xlabel("帧 (10.7ms / 帧)")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def pick_test_records(records: List[dict], langs: List[str], sample_ids: Optional[List[str]] = None) -> List[dict]:
    """Select explicitly requested sample IDs or one mid-length clip per requested language."""
    if sample_ids:
        by_id = {r["id"]: r for r in records}
        return [by_id[sid] for sid in sample_ids if sid in by_id]
    by_lang: Dict[str, List[dict]] = defaultdict(list)
    for r in records:
        if 3.0 <= float(r.get("duration", 0.0)) <= 8.5:
            by_lang[r.get("language", "zh")].append(r)
    chosen: List[dict] = []
    for lg in langs:
        pool = by_lang.get(lg) or [r for r in records if r.get("language") == lg]
        if pool:
            chosen.append(pool[0])
    return chosen


def main() -> None:
    project_root = find_project_root(Path(__file__))
    parser = argparse.ArgumentParser(description="Test Z_jepa -> Flow -> Vocos audio reconstruction.")
    parser.add_argument("--stage1-ckpt", type=str, default=None, help="Optional Stage 1 ckpt override.")
    parser.add_argument("--flow-ckpt", type=str, default=None, help="Optional Flow ckpt override.")
    parser.add_argument("--vocoder-ckpt", type=str, default="checkpoints/vocoder/pretrained_24khz.safetensors")
    parser.add_argument("--version", type=str, default="auto", help="Version prefix tag (e.g. v2, v3, auto).")
    parser.add_argument("--langs", type=str, default="zh,en,ja,yue")
    parser.add_argument("--sample-ids", type=str, default=None, help="Optional comma-separated exact clip IDs.")
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--solver", type=str, default=None, help="ODE solver ('midpoint' or 'euler'; defaults to ckpt config).")
    parser.add_argument("--cfg-scale", type=float, default=None, help="CFG guidance scale (defaults to ckpt config, e.g. 1.3 for V4).")
    parser.add_argument("--infer-sigma", type=float, default=None, help="Override inference noise std (e.g. 0.0, 0.35, 0.50).")
    parser.add_argument("--sway-s", type=float, default=None, help="Optional F5-TTS Sway Sampling s (e.g. -1.0 or 0.8).")
    parser.add_argument("--crossfade-ms", type=float, default=40.0, help="Prompt boundary linear cross-fade in ms.")
    parser.add_argument("--out-dir", type=str, default="outputs/reconstruct")
    args = parser.parse_args()

    device = select_device()
    if args.flow_ckpt is not None:
        flow_ckpt_path = resolve_project_path(args.flow_ckpt, project_root, True)
        flow_tag = ""
    else:
        flow_ckpt_path, flow_tag = find_latest_version_ckpt(
            resolve_project_path("checkpoints/stage3_flow/latest.safetensors", project_root),
            requested_version=args.version,
        )
        if flow_ckpt_path.name.endswith("latest.safetensors"):
            ema_candidate = flow_ckpt_path.with_name(
                flow_ckpt_path.name.replace("latest.safetensors", "best_ema.safetensors")
            )
            if ema_candidate.is_file():
                flow_ckpt_path = ema_candidate
    fl_state, fl_meta = load_checkpoint(flow_ckpt_path, device="cpu")
    version_tag = (
        normalize_version_tag(args.version)
        if args.version.strip().lower() != "auto"
        else str(fl_meta.get("version") or flow_tag or "v1")
    )

    if args.stage1_ckpt is not None:
        stage1_ckpt_path = resolve_project_path(args.stage1_ckpt, project_root, True)
    else:
        recorded_s1 = Path(str(fl_meta.get("stage1_ckpt", ""))) if fl_meta.get("stage1_ckpt") else None
        if recorded_s1 is not None and recorded_s1.is_file():
            stage1_ckpt_path = recorded_s1
        else:
            stage1_ckpt_path, _ = find_latest_version_ckpt(
                resolve_project_path("checkpoints/stage1/latest.safetensors", project_root),
                requested_version=version_tag,
            )
    s1_state, s1_meta = load_checkpoint(stage1_ckpt_path, device="cpu")
    print(f"[Eval Version] {version_tag} | stage1={stage1_ckpt_path.name} | flow={flow_ckpt_path.name}")

    cfg = fl_meta["config"]
    acfg = AudioConfig(**cfg["audio"])
    mel_stats = fl_meta["mel_stats"]
    mel_mean = float(mel_stats["mel_mean"])
    mel_std = float(mel_stats["mel_std"])

    # Load frozen Stage 1 Speech-JEPA
    s1_model_cfg = SpeechJEPAConfig(n_mels=acfg.n_mels, patch_size=acfg.patch_size, **s1_meta["config"]["model"])
    jepa = SpeechJEPA(s1_model_cfg).to(device)
    jepa.load_state_dict(s1_state)
    jepa.eval()

    # Load Stage 3 FlowDecoder
    flow_cfg = FlowDecoderConfig(**fl_meta["flow_config"])
    flow = FlowDecoder(flow_cfg).to(device)
    flow.load_state_dict(fl_state)
    flow.eval()

    is_v4_flow = "solver" in fl_meta.get("flow_config", {})
    eff_cfg_scale = (
        args.cfg_scale
        if args.cfg_scale is not None
        else float(cfg.get("flow", {}).get("cfg_scale", 1.3 if is_v4_flow else 1.0))
    )
    eff_solver = args.solver if args.solver is not None else flow_cfg.solver
    eff_sway_s = args.sway_s if args.sway_s is not None else flow_cfg.sway_s
    eff_infer_sigma = args.infer_sigma if args.infer_sigma is not None else flow_cfg.infer_sigma
    print(
        f"[Flow Config] ckpt={flow_ckpt_path} | solver={eff_solver} | steps={args.steps} | "
        f"cfg={eff_cfg_scale:.2f} | prior_sigma={flow_cfg.prior_sigma:.3f} | "
        f"infer_sigma={eff_infer_sigma:.3f} | sway_s={eff_sway_s}"
    )

    # Load Vocos (auto-fetch ModelScope 24kHz pretrained safetensors if missing, else fallback)
    voc_path = resolve_project_path(args.vocoder_ckpt, project_root, True)
    vocos: Optional[Vocos] = None
    if not voc_path.is_file() and args.vocoder_ckpt.endswith("pretrained_24khz.safetensors"):
        download_pretrained_vocos_24khz(voc_path, mel_mean=mel_mean, mel_std=mel_std)
    if voc_path.is_file():
        vocos, v_meta = load_vocos_checkpoint(voc_path, device=device, mel_stats=mel_stats)
        print(f"Loaded Vocos from {voc_path} (expects_normalized={vocos.cfg.expects_normalized})")
    else:
        print("Vocos checkpoint not found; falling back to Griffin-Lim baseline.")

    manifest_path = resolve_project_path(cfg["data"]["manifest_path"], project_root)
    data_root = resolve_project_path(cfg["data"]["data_root"], project_root)
    records = load_manifest(manifest_path)
    sample_id_list = [s.strip() for s in args.sample_ids.split(",") if s.strip()] if args.sample_ids else None
    selected = pick_test_records(records, [s.strip() for s in args.langs.split(",") if s.strip()], sample_ids=sample_id_list)
    crossfade_frames = max(0, int(round((args.crossfade_ms / 1000.0) * acfg.sample_rate / acfg.hop_length)))

    frontend = AudioFrontend(acfg, mel_mean=mel_mean, mel_std=mel_std)
    out_dir = resolve_project_path(args.out_dir, project_root)
    if args.out_dir == "outputs/reconstruct" and version_tag:
        out_dir = resolve_versioned_dir(out_dir, version_tag)
    out_dir.mkdir(parents=True, exist_ok=True)

    for rec in selected:
        sid = rec["id"]
        wav_gt, mel_gt = frontend.extract_from_file(data_root / rec["audio"], apply_norm=True)
        mel_gt = mel_gt.unsqueeze(0).to(device)  # [1, T_mel, n_mels]
        t_mel = mel_gt.size(1)
        n_tok = t_mel // acfg.patch_size
        pad_mask = torch.ones((1, n_tok), dtype=torch.bool, device=device)
        mel_valid_mask = torch.ones((1, t_mel), dtype=torch.bool, device=device)

        with torch.no_grad():
            z_jepa = jepa.extract_target_latents(mel_gt, pad_mask=pad_mask)
            # 1. Pure Z_jepa reconstruction (PriorNet + Flow, no Mel prompt)
            mel_pure, mel_prior = flow.sample(
                z_jepa=z_jepa,
                mel_valid_mask=mel_valid_mask,
                steps=args.steps,
                cfg_scale=eff_cfg_scale,
                seed=42,
                infer_sigma=args.infer_sigma,
                sway_s=args.sway_s,
                solver=eff_solver,
                return_prior=True,
            )
            # 2. Z_jepa + first ~1.5s prefix Mel prompt
            prompt_frames = min(150, max(40, t_mel // 4))
            pmask = torch.zeros((1, t_mel), dtype=torch.bool, device=device)
            pmask[:, :prompt_frames] = True
            mel_prompted = flow.sample(
                z_jepa=z_jepa,
                mel_valid_mask=mel_valid_mask,
                x_prompt=mel_gt,
                prompt_mask=pmask,
                steps=args.steps,
                cfg_scale=eff_cfg_scale,
                seed=42,
                infer_sigma=args.infer_sigma,
                sway_s=args.sway_s,
                solver=eff_solver,
                crossfade_frames=crossfade_frames,
            )

        l1_prior = float(F.l1_loss(mel_prior, mel_gt).item())
        l1_pure = float(F.l1_loss(mel_pure, mel_gt).item())
        l1_prm = float(F.l1_loss(mel_prompted[:, prompt_frames:], mel_gt[:, prompt_frames:]).item())

        wav_gt_np = wav_gt.squeeze(0).numpy()
        wav_voc_gt = decode_mel_to_wav(mel_gt, vocos, acfg, mel_mean, mel_std)
        wav_prior = decode_mel_to_wav(mel_prior, vocos, acfg, mel_mean, mel_std)
        wav_pure = decode_mel_to_wav(mel_pure, vocos, acfg, mel_mean, mel_std)
        wav_prompt = decode_mel_to_wav(mel_prompted, vocos, acfg, mel_mean, mel_std)

        sf.write(str(out_dir / apply_version_prefix(f"{sid}_0_orig.wav", version_tag)), wav_gt_np, acfg.sample_rate)
        sf.write(str(out_dir / apply_version_prefix(f"{sid}_1_vocos_gt.wav", version_tag)), wav_voc_gt, acfg.sample_rate)
        sf.write(str(out_dir / apply_version_prefix(f"{sid}_2a_prior_only.wav", version_tag)), wav_prior, acfg.sample_rate)
        sf.write(str(out_dir / apply_version_prefix(f"{sid}_2_z_jepa_only.wav", version_tag)), wav_pure, acfg.sample_rate)
        sf.write(str(out_dir / apply_version_prefix(f"{sid}_3_z_jepa_prompted.wav", version_tag)), wav_prompt, acfg.sample_rate)
        save_mel_comparison_plot(
            mel_gt,
            mel_prior,
            mel_pure,
            mel_prompted,
            sid,
            out_dir / apply_version_prefix(f"mel_compare_{sid}.png", version_tag),
            flow_label="OT-CFM Flow" if is_v4_flow else "x1-Residual Flow",
        )

        rt_gt = compute_raw_wav_mel_l1(wav_gt, wav_voc_gt, frontend)
        rt_prior = compute_raw_wav_mel_l1(wav_gt, wav_prior, frontend)
        rt_pure = compute_raw_wav_mel_l1(wav_gt, wav_pure, frontend)
        rt_prm = compute_raw_wav_mel_l1(wav_gt, wav_prompt, frontend)
        print(
            f"[{sid} | {rec['language']}] norm_L1(prior/flow/prm)=({l1_prior:.4f}/{l1_pure:.4f}/{l1_prm:.4f}) | "
            f"freq_sharp(gt/prior/flow)=({spectral_sharpness(mel_gt):.3f}/{spectral_sharpness(mel_prior):.3f}/{spectral_sharpness(mel_pure):.3f}) | "
            f"wav_raw_L1(vocGT/prior/flow/prm)=({rt_gt:.3f}/{rt_prior:.3f}/{rt_pure:.3f}/{rt_prm:.3f})"
        )

    print(f"All reconstructed audio & Mel comparison plots saved to: {out_dir}")


if __name__ == "__main__":
    main()
