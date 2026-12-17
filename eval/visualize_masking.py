"""Visualize 1D time-slicing (PatchEmbed) and contiguous block masking for Speech-JEPA."""

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.audio_frontend import AudioConfig, AudioFrontend
from data.masking import MaskConfig, sample_batch_masks
from data.paths import apply_version_prefix, find_project_root, pick_next_version, resolve_project_path


def configure_cjk_fonts() -> None:
    plt.rcParams["font.sans-serif"] = [
        "PingFang SC",
        "Hiragino Sans GB",
        "STHeiti",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def make_demo_speech_waveform(sample_rate: int = 24000, duration_sec: float = 3.2) -> torch.Tensor:
    """Generate a synthetic speech-like formant + harmonic waveform for offline smoke testing."""
    t = torch.linspace(0, duration_sec, int(sample_rate * duration_sec))
    # Time-varying fundamental frequency F0 (140Hz -> 210Hz -> 130Hz)
    f0 = 165.0 + 35.0 * torch.sin(2 * np.pi * 0.9 * t)
    phase = 2 * np.pi * torch.cumsum(f0 / sample_rate, dim=0)
    # Harmonic stack + formant-like modulation + syllable amplitude envelope
    harmonics = (
        0.55 * torch.sin(phase)
        + 0.35 * torch.sin(2 * phase)
        + 0.25 * torch.sin(3 * phase)
        + 0.15 * torch.sin(5 * phase)
        + 0.08 * torch.sin(8 * phase)
    )
    envelope = (
        0.5 * (1.0 + torch.sin(2 * np.pi * 3.1 * t - 0.6))
        * torch.where((t > 1.35) & (t < 1.55), torch.tensor(0.08), torch.tensor(1.0))
    )
    breath = 0.03 * torch.randn_like(t)
    wav = (harmonics * envelope + breath).unsqueeze(0)
    return AudioFrontend.normalize_peak(wav)


def plot_slicing_and_masking(
    wav: torch.Tensor,
    mel: torch.Tensor,
    context_mask: torch.Tensor,
    target_mask: torch.Tensor,
    audio_cfg: AudioConfig,
    output_path: Path,
    title_suffix: str = "",
) -> None:
    """Render a 4-panel visual diagram of waveform -> Mel -> 1D slicing -> JEPA masking."""
    configure_cjk_fonts()
    patch_size = audio_cfg.patch_size
    n_frames, n_mels = mel.shape
    n_tokens = n_frames // patch_size
    frame_ms = 1000.0 * audio_cfg.hop_length / audio_cfg.sample_rate
    token_ms = frame_ms * patch_size
    duration_sec = n_frames * frame_ms / 1000.0

    mel_np = mel.cpu().numpy().T  # [n_mels, T_mel]
    ctx_np = context_mask[:n_tokens].cpu().numpy()
    tgt_np = target_mask[:n_tokens].cpu().numpy()
    wav_np = wav.squeeze(0).cpu().numpy()
    t_wav = np.linspace(0, len(wav_np) / audio_cfg.sample_rate, len(wav_np))

    fig, axes = plt.subplots(
        4, 1, figsize=(14, 9.5), dpi=160,
        gridspec_kw={"height_ratios": [1.0, 2.2, 0.85, 0.85], "hspace": 0.42},
    )

    # 1. Waveform
    ax0 = axes[0]
    ax0.plot(t_wav, wav_np, color="#2563EB", linewidth=0.6)
    ax0.set_xlim(0, duration_sec)
    ax0.set_ylim(-1.05, 1.05)
    ax0.set_ylabel("振幅")
    ax0.set_title(
        f"1. 原始人声波形 ({audio_cfg.sample_rate} Hz 单声道, 时长 {duration_sec:.2f}s){title_suffix}",
        loc="left", fontsize=11, fontweight="bold",
    )
    ax0.grid(alpha=0.25)

    # 2. Log-Mel Spectrogram + 1D time-slicing grid + shaded masked regions
    ax1 = axes[1]
    ax1.imshow(
        mel_np,
        aspect="auto",
        origin="lower",
        extent=[0, duration_sec, 0, n_mels],
        cmap="magma",
    )
    # Draw vertical 1D patch grid lines every `patch_size` frames (40ms)
    for tok_idx in range(0, n_tokens + 1):
        x_sec = tok_idx * token_ms / 1000.0
        ax1.axvline(x_sec, color="white", alpha=0.22, linewidth=0.6)
        if tok_idx < n_tokens and tgt_np[tok_idx]:
            ax1.axvspan(
                tok_idx * token_ms / 1000.0,
                (tok_idx + 1) * token_ms / 1000.0,
                color="#38BDF8", alpha=0.32,
            )
            ax1.plot(
                [tok_idx * token_ms / 1000.0, (tok_idx + 1) * token_ms / 1000.0],
                [n_mels - 1.5, n_mels - 1.5],
                color="#38BDF8", linewidth=3.5,
            )
    ax1.set_xlim(0, duration_sec)
    ax1.set_ylim(0, n_mels)
    ax1.set_ylabel(f"Mel 频带 ({n_mels}维)")
    ax1.set_title(
        f"2. Log-Mel 频谱与 1D 时间切块（白色竖线每 {token_ms:.0f}ms 切 1 Token，共 {n_tokens} 块；亮蓝遮罩=被挡住考题）",
        loc="left", fontsize=11, fontweight="bold",
    )

    # 3. Context Encoder view vs Target Encoder view
    ax2 = axes[2]
    for i in range(n_tokens):
        x0 = i * token_ms / 1000.0
        w = token_ms / 1000.0
        if ctx_np[i]:
            rect = mpatches.Rectangle((x0, 0.08), w * 0.9, 0.72, facecolor="#10B981", edgecolor="#065F46", linewidth=0.6)
        else:
            rect = mpatches.Rectangle((x0, 0.08), w * 0.9, 0.72, facecolor="#E5E7EB", edgecolor="#9CA3AF", linestyle="--", linewidth=0.6)
        ax2.add_patch(rect)
    ax2.set_xlim(0, duration_sec)
    ax2.set_ylim(0, 1.28)
    ax2.set_yticks([])
    ctx_patch = mpatches.Patch(color="#10B981", label=f"学生 Context Encoder 可见块 ({int(ctx_np.sum())} 块)")
    drop_patch = mpatches.Patch(facecolor="#E5E7EB", edgecolor="#9CA3AF", linestyle="--", label=f"已直接丢弃块 ({int(tgt_np.sum())} 块, 不送入学生)")
    ax2.legend(handles=[ctx_patch, drop_patch], loc="upper right", fontsize=8.5, ncol=2, frameon=True)
    ax2.set_title("3. 学生编码器 (Context Encoder) 实际看到的输入（只算绿色块，不填 0）", loc="left", fontsize=11, fontweight="bold")

    # 4. Predictor reconstruction targets vs Target Encoder ground truth
    ax3 = axes[3]
    for i in range(n_tokens):
        x0 = i * token_ms / 1000.0
        w = token_ms / 1000.0
        if tgt_np[i]:
            rect = mpatches.Rectangle((x0, 0.08), w * 0.9, 0.72, facecolor="#EF4444", edgecolor="#7F1D1D", linewidth=0.6)
        else:
            rect = mpatches.Rectangle((x0, 0.08), w * 0.9, 0.72, facecolor="#93C5FD", edgecolor="#1E40AF", linewidth=0.6)
        ax3.add_patch(rect)
    ax3.set_xlim(0, duration_sec)
    ax3.set_ylim(0, 1.28)
    ax3.set_yticks([])
    ax3.set_xlabel("时间 (秒)")
    pred_patch = mpatches.Patch(color="#EF4444", label=f"[MASK] 考题预测位 ({int(tgt_np.sum())} 块, 老师看全片给出答案)")
    keep_patch = mpatches.Patch(color="#93C5FD", label="学生上下文特征 H_ctx")
    ax3.legend(handles=[keep_patch, pred_patch], loc="upper right", fontsize=8.5, ncol=2, frameon=True)
    ax3.set_title("4. 预测器 (Predictor) 拼回序列猜考题，并与老师 (EMA Target Encoder) 算隐空间 Loss", loc="left", fontsize=11, fontweight="bold")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    project_root = find_project_root(Path(__file__))
    parser = argparse.ArgumentParser(description="Visualize Speech-JEPA 1D slicing and block masking.")
    parser.add_argument("--config", type=str, default="configs/stage1_jepa.yaml")
    parser.add_argument("--audio", type=str, default=None, help="Optional real wav file; uses demo wave if omitted.")
    parser.add_argument("--out", type=str, default="outputs/slicing_masking_demo.png")
    parser.add_argument("--version", type=str, default="auto", help="Version prefix tag (e.g. v2, auto).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config_path = resolve_project_path(args.config, project_root=project_root, prefer_existing_cwd=True)
    cfg_dict = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    audio_cfg = AudioConfig(**cfg_dict["audio"])
    mask_cfg = MaskConfig(**cfg_dict["masking"])
    frontend = AudioFrontend(audio_cfg)

    if args.audio:
        audio_path = resolve_project_path(args.audio, project_root=project_root, prefer_existing_cwd=True)
        wav, mel = frontend.extract_from_file(audio_path, apply_norm=False)
        suffix = f" - {audio_path.name}"
    else:
        wav = make_demo_speech_waveform(audio_cfg.sample_rate, duration_sec=3.2)
        mel = frontend.waveform_to_mel(wav, apply_norm=False)
        suffix = " [示例语音波形]"

    n_tokens = mel.size(0) // audio_cfg.patch_size
    gen = torch.Generator().manual_seed(args.seed)
    ctx_mask, tgt_mask, _ = sample_batch_masks(
        torch.tensor([n_tokens], dtype=torch.long),
        max_tokens=n_tokens,
        cfg=mask_cfg,
        generator=gen,
    )

    out_path = resolve_project_path(args.out, project_root=project_root)
    version_tag = pick_next_version(args.version, search_roots=[out_path.parent], match_suffixes=["slicing_masking_"])
    out_path = out_path.parent / apply_version_prefix(out_path.name, version_tag)
    plot_slicing_and_masking(wav, mel, ctx_mask[0], tgt_mask[0], audio_cfg, out_path, title_suffix=suffix)
    token_ms = 1000.0 * audio_cfg.hop_length * audio_cfg.patch_size / audio_cfg.sample_rate
    print(f"Saved visualization to: {out_path}")
    print(f"Mel shape: {tuple(mel.shape)} -> {n_tokens} tokens ({token_ms:.1f}ms/token)")
    print(f"Context tokens: {int(ctx_mask.sum())}, Target masked tokens: {int(tgt_mask.sum())} ({100.0 * tgt_mask.sum() / n_tokens:.1f}%)")


if __name__ == "__main__":
    main()
