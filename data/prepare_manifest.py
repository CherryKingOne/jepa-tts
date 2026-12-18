"""Download, clean (5-gate filter), normalize (24kHz mono WAV), and build dataset/manifest.jsonl.

Supports:
  - Mode A: 3,000 Mandarin clips (for fast single-language audio quality verification)
  - Mode B: 3,000 Multilingual + Chinese Dialect clips:
      zh (35%, 1050) + en (25%, 750) + ja (12%, 360) + ko (8%, 240)
      + dialects 20% (yue 180, wuu 120, nan 120, mandarin subdialects 180)

All streams/archives use ModelScope public endpoints and clean up temporary shards immediately.
"""

import argparse
import csv
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from typing import Any, Dict, Iterable, List, Optional, Tuple

import fsspec
import numpy as np
import pyarrow.parquet as pq
import requests
import soundfile as sf
import torch
import torchaudio
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.audio_frontend import AudioConfig, AudioFrontend, high_freq_ratio, trim_silence
from data.paths import find_project_root, resolve_project_path
from data.text_frontend import normalize_text

TARGET_SR = 24000
MIN_DUR = 1.2
MAX_DUR = 15.0

MODE_B_RATIOS: Dict[str, float] = {
    "zh": 0.35,
    "en": 0.25,
    "ja": 0.12,
    "ko": 0.08,
    "yue": 0.06,
    "wuu": 0.04,
    "nan": 0.04,
    "ke_dialect": 0.06,
}

KESPEECH_DIALECT_MAP: Dict[str, str] = {
    "Southwestern": "sc",
    "Northeastern": "db",
    "Zhongyuan": "zy",
    "Jiang-Huai": "jh",
    "Ji-Lu": "jl",
    "Jiao-Liao": "jiao",
    "Lan-Yin": "ly",
    "Beijing": "bj",
}

BAD_TEXT_RE = re.compile(r"(\[音乐\]|\[笑声\]|\[掌声\]|\[BGM\]|<unk>|♪|http[s]?://)", re.IGNORECASE)


def decode_audio_bytes(raw_bytes: bytes) -> Tuple[np.ndarray, int]:
    """Decode audio bytes (mp3/wav/flac/ogg) to float32 mono numpy array and original sample rate."""
    try:
        wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
        return wav.mean(axis=1), int(sr)
    except Exception:
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("Audio decode failed via soundfile and 'ffmpeg' is not installed in PATH.")
        proc = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "wav", "-ac", "1", "pipe:1"],
            input=raw_bytes,
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout:
            raise RuntimeError(f"Audio decode failed: {proc.stderr.decode(errors='ignore')[:120]}")
        wav, sr = sf.read(io.BytesIO(proc.stdout), dtype="float32", always_2d=True)
        return wav.mean(axis=1), int(sr)


def clean_and_validate_text(text: str, lang: str, duration: float) -> Optional[str]:
    """Clean text and verify script + speech-rate sanity for the target language."""
    if not text:
        return None
    if lang == "nan":
        # Common Voice Taiwanese Minnan includes POJ annotations inside parentheses: 誠讚（tsiânn tsán）
        text = re.sub(r"（[^）]*）|\([^)]*\)", "", text)
    text = normalize_text(text)
    if not text or BAD_TEXT_RE.search(text):
        return None

    non_space = re.sub(r"\s+", "", text)
    if not non_space:
        return None
    rate = len(non_space) / max(duration, 1e-3)

    if lang == "zh":
        cjk_count = len(re.findall(r"[\u4e00-\u9fff]", non_space))
        if cjk_count < 2 or cjk_count / len(non_space) < 0.5 or not (1.4 <= rate <= 8.5):
            return None
    elif lang == "en":
        ascii_letters = len(re.findall(r"[a-zA-Z]", non_space))
        if ascii_letters < 4 or ascii_letters / len(non_space) < 0.6 or not (3.5 <= rate <= 26.0):
            return None
    elif lang == "ja":
        kana = len(re.findall(r"[\u3040-\u30ff]", non_space))
        if kana < 2 or not (1.4 <= rate <= 12.0):
            return None
    elif lang == "ko":
        hangul = len(re.findall(r"[\uac00-\ud7af]", non_space))
        if hangul < 2 or hangul / len(non_space) < 0.5 or not (1.4 <= rate <= 12.0):
            return None
    else:
        # Chinese dialects (yue, wuu, nan, sc, db, zy, jh, etc.)
        cjk_count = len(re.findall(r"[\u4e00-\u9fff]", non_space))
        if cjk_count < 2 or not (1.2 <= rate <= 9.5):
            return None

    return text


def process_and_save_clip(
    raw_bytes: bytes,
    raw_text: str,
    speaker: str,
    language: str,
    sample_id: str,
    source_name: str,
    out_root: Path,
    dnsmos: Optional[float] = None,
    min_dnsmos: float = 2.8,
    min_orig_sr: int = 16000,
) -> Optional[Dict[str, Any]]:
    """Apply the 5-gate cleaning pipeline and write 24kHz mono WAV to dataset/wavs/{lang}/."""
    if dnsmos is not None and dnsmos < min_dnsmos:
        return None

    try:
        wav, orig_sr = decode_audio_bytes(raw_bytes)
    except Exception:
        return None

    if orig_sr < min_orig_sr:
        return None

    # Gate 1: Reject upsampled phone-bandwidth audio (e.g. claimed >=24kHz with empty >6kHz spectrum)
    if orig_sr >= 24000:
        hf = high_freq_ratio(wav, orig_sr, cutoff_hz=6000.0)
        if hf is not None and hf < 1e-4:
            return None

    # Gate 2: Trim silence & check duration
    wav = trim_silence(wav, orig_sr, top_db=35.0, keep_margin_sec=0.08)
    dur = len(wav) / float(orig_sr)
    if not (MIN_DUR <= dur <= MAX_DUR):
        return None

    # Gate 4 (RMS check against silent / clipped files)
    rms = float(np.sqrt(np.mean(wav * wav) + 1e-12))
    if rms < 0.005:
        return None

    # Gate 3: Text cleaning + script & speech-rate check
    cleaned_text = clean_and_validate_text(raw_text, language, dur)
    if cleaned_text is None:
        return None

    # Gate 5: Resample to 24kHz mono + peak normalize + write WAV
    wav_t = torch.from_numpy(wav).unsqueeze(0)
    if orig_sr != TARGET_SR:
        wav_t = torchaudio.functional.resample(wav_t, orig_freq=orig_sr, new_freq=TARGET_SR)
    wav_t = AudioFrontend.normalize_peak(wav_t, target_db=-1.0)

    rel_audio = Path("wavs") / language / f"{sample_id}.wav"
    abs_audio = out_root / rel_audio
    abs_audio.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(abs_audio), wav_t.squeeze(0).numpy(), TARGET_SR, subtype="PCM_16")

    return {
        "id": sample_id,
        "audio": rel_audio.as_posix(),
        "text": cleaned_text,
        "speaker": speaker,
        "language": language,
        "duration": round(wav_t.size(1) / float(TARGET_SR), 3),
        "orig_sr": orig_sr,
        "source": source_name,
    }


def stream_download_file(url: str, dest: Path, desc: str) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    with requests.get(url, stream=True, timeout=30) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        with open(dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=desc) as pbar:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
    return dest


def collect_emilia(
    lang: str,
    target_count: int,
    out_root: Path,
    start_shard: int = 0,
    max_shards: int = 250,
    id_offset: int = 0,
    shard_state: Optional[Dict[str, int]] = None,
) -> List[Dict[str, Any]]:
    """Stream Emilia-Dataset tar shards directly over HTTP (no full-tar saved to disk)."""
    if target_count <= 0:
        return []
    lang_upper = lang.upper()
    records: List[Dict[str, Any]] = []
    shard_idx = start_shard
    pbar = tqdm(total=target_count, desc=f"Emilia [{lang}]", unit="clip")

    while len(records) < target_count and shard_idx < start_shard + max_shards:
        shard_name = f"{lang_upper}-B{shard_idx:06d}.tar"
        url = f"https://modelscope.cn/datasets/modelscope/Emilia-Dataset/resolve/master/Emilia/{lang_upper}/{shard_name}"
        r = requests.get(url, stream=True, timeout=30)
        if r.status_code != 200:
            break
        r.raw.decode_content = True
        pending_meta: Dict[str, dict] = {}
        try:
            with tarfile.open(fileobj=r.raw, mode="r|*") as tf:
                for member in tf:
                    if not member.isfile():
                        continue
                    stem = member.name.rsplit(".", 1)[0]
                    if member.name.endswith(".json"):
                        fobj = tf.extractfile(member)
                        if fobj is not None:
                            pending_meta[stem] = json.load(fobj)
                    elif member.name.endswith((".mp3", ".wav", ".flac")):
                        meta = pending_meta.pop(stem, None)
                        fobj = tf.extractfile(member)
                        if meta is None or fobj is None:
                            continue
                        raw_bytes = fobj.read()
                        clip_num = id_offset + len(records)
                        idx_str = f"{lang}_{clip_num:06d}" if clip_num >= 100000 else f"{lang}_{clip_num:05d}"
                        rec = process_and_save_clip(
                            raw_bytes=raw_bytes,
                            raw_text=meta.get("text", ""),
                            speaker=str(meta.get("speaker") or f"emilia_{lang}_unk"),
                            language=lang,
                            sample_id=idx_str,
                            source_name=f"Emilia/{shard_name}",
                            out_root=out_root,
                            dnsmos=meta.get("dnsmos"),
                            min_dnsmos=2.9,
                            min_orig_sr=24000,
                        )
                        if rec is not None:
                            records.append(rec)
                            pbar.update(1)
                            if len(records) >= target_count:
                                break
        finally:
            r.close()
        shard_idx += 1

    pbar.close()
    if shard_state is not None:
        shard_state[lang] = shard_idx
    return records


def collect_cantonese(target_count: int, out_root: Path, tmp_dir: Path) -> List[Dict[str, Any]]:
    """Download CommonVoice Cantonese-CHS trainsets zip, extract clean yue clips, then clean temp."""
    if target_count <= 0:
        return []
    base = "https://modelscope.cn/datasets/modelscope/speech_asr_commonvoice_cantonese-CHS_trainsets/resolve/master"
    csv_resp = requests.get(f"{base}/speech_asr_commonvoice_cantonese-CHS_trainsets.csv", timeout=20)
    csv_resp.raise_for_status()
    rows = list(csv.DictReader(io.StringIO(csv_resp.content.decode("utf-8"))))
    text_by_file = {row["Audio:FILE"]: row["Text:LABEL"] for row in rows}
    text_by_name = {Path(row["Audio:FILE"]).name: row["Text:LABEL"] for row in rows}

    zip_path = stream_download_file(
        f"{base}/speech_asr_commonvoice_cantonese-CHS_trainsets.zip",
        tmp_dir / "cv_yue_train.zip",
        desc="Download CV-Cantonese zip",
    )

    records: List[Dict[str, Any]] = []
    pbar = tqdm(total=target_count, desc="Cantonese [yue]", unit="clip")
    with zipfile.ZipFile(zip_path, "r") as zf:
        for idx, info in enumerate(zf.infolist()):
            if info.is_dir():
                continue
            fname = info.filename
            text = text_by_file.get(fname) or text_by_name.get(Path(fname).name)
            if not text:
                continue
            raw_bytes = zf.read(info)
            rec = process_and_save_clip(
                raw_bytes=raw_bytes,
                raw_text=text,
                speaker=f"yue_cv_{idx:05d}",
                language="yue",
                sample_id=f"yue_{len(records):05d}",
                source_name="ModelScope/CV-Cantonese-CHS",
                out_root=out_root,
                min_orig_sr=16000,
            )
            if rec is not None:
                records.append(rec)
                pbar.update(1)
                if len(records) >= target_count:
                    break
    pbar.close()
    zip_path.unlink(missing_ok=True)
    return records


def collect_minnan(target_count: int, out_root: Path) -> List[Dict[str, Any]]:
    """Stream Taiwanese Minnan CommonVoice Corpus tar.gz shards over HTTP."""
    if target_count <= 0:
        return []
    shards = ["Corpus-10.0.tar.gz", "Corpus-11.0.tar.gz", "Corpus-12.0.tar.gz"]
    records: List[Dict[str, Any]] = []
    seen_clips: set[str] = set()
    pbar = tqdm(total=target_count, desc="Minnan [nan]", unit="clip")

    for shard in shards:
        if len(records) >= target_count:
            break
        url = f"https://modelscope.cn/datasets/pengzhendong/Common-Voice-Taiwanese-Minnan/resolve/master/{shard}"
        r = requests.get(url, stream=True, timeout=30)
        if r.status_code != 200:
            continue
        r.raw.decode_content = True
        meta_by_clip: Dict[str, Tuple[str, str]] = {}
        try:
            with tarfile.open(fileobj=r.raw, mode="r|gz") as tf:
                for member in tf:
                    if not member.isfile():
                        continue
                    if member.name.endswith(("validated.tsv", "train.tsv", "dev.tsv")):
                        fobj = tf.extractfile(member)
                        if fobj is None:
                            continue
                        tsv_text = fobj.read().decode("utf-8", errors="replace")
                        for row in csv.DictReader(io.StringIO(tsv_text), delimiter="\t"):
                            clip_name = row.get("path", "")
                            down_votes = int(row.get("down_votes") or 0)
                            if clip_name and down_votes == 0 and clip_name not in meta_by_clip:
                                spk = "nan_" + (row.get("client_id") or "unk")[:10]
                                meta_by_clip[clip_name] = (row.get("sentence", ""), spk)
                    elif "/clips/" in member.name and member.name.endswith((".mp3", ".wav")):
                        clip_name = Path(member.name).name
                        if clip_name not in meta_by_clip or clip_name in seen_clips:
                            continue
                        seen_clips.add(clip_name)
                        raw_text, spk = meta_by_clip[clip_name]
                        fobj = tf.extractfile(member)
                        if fobj is None:
                            continue
                        rec = process_and_save_clip(
                            raw_bytes=fobj.read(),
                            raw_text=raw_text,
                            speaker=spk,
                            language="nan",
                            sample_id=f"nan_{len(records):05d}",
                            source_name=f"ModelScope/CV-Taiwanese-Minnan-{shard}",
                            out_root=out_root,
                            min_orig_sr=16000,
                        )
                        if rec is not None:
                            records.append(rec)
                            pbar.update(1)
                            if len(records) >= target_count:
                                break
        finally:
            r.close()
    pbar.close()
    if shard_state is not None:
        shard_state[lang] = shard_idx
    return records


def extract_audio_bytes_from_pq_cell(cell: Any) -> Optional[bytes]:
    if isinstance(cell, dict):
        return cell.get("bytes")
    if isinstance(cell, (bytes, bytearray)):
        return bytes(cell)
    return None


def collect_wu(target_count: int, out_root: Path, tmp_dir: Path) -> List[Dict[str, Any]]:
    """Download WenetSpeech-Wu-Bench asr.parquet, extract clean wuu clips, then delete parquet."""
    if target_count <= 0:
        return []
    url = "https://modelscope.cn/datasets/ASLP-lab/WenetSpeech-Wu-Bench/resolve/master/understanding/asr.parquet"
    pq_path = stream_download_file(url, tmp_dir / "wu_asr.parquet", desc="Download Wu-Bench asr.parquet")

    pf = pq.ParquetFile(pq_path)
    records: List[Dict[str, Any]] = []
    pbar = tqdm(total=target_count, desc="Wu [wuu]", unit="clip")
    for batch in pf.iter_batches(batch_size=256, columns=["utt_id", "audio", "label"]):
        data = batch.to_pydict()
        for utt_id, audio_cell, label in zip(data["utt_id"], data["audio"], data["label"]):
            raw_bytes = extract_audio_bytes_from_pq_cell(audio_cell)
            if not raw_bytes:
                continue
            parts = str(utt_id).split("_")
            spk = "_".join(parts[:2]) if len(parts) >= 2 else str(utt_id)
            rec = process_and_save_clip(
                raw_bytes=raw_bytes,
                raw_text=str(label),
                speaker=f"wuu_{spk}",
                language="wuu",
                sample_id=f"wuu_{len(records):05d}",
                source_name="ModelScope/WenetSpeech-Wu-Bench",
                out_root=out_root,
                min_orig_sr=16000,
            )
            if rec is not None:
                records.append(rec)
                pbar.update(1)
                if len(records) >= target_count:
                    break
        if len(records) >= target_count:
            break
    pbar.close()
    pq_path.unlink(missing_ok=True)
    return records


def collect_kespeech_dialects(target_count: int, out_root: Path) -> List[Dict[str, Any]]:
    """Read KeSpeech row groups over HTTP Range, balancing across non-Mandarin Chinese subdialects."""
    if target_count <= 0:
        return []
    fs = fsspec.filesystem("https")
    records: List[Dict[str, Any]] = []
    per_dialect_cap = max(25, target_count // 4)
    dialect_counts: Dict[str, int] = {}
    pbar = tqdm(total=target_count, desc="KeSpeech [subdialects]", unit="clip")

    for shard_idx in range(8):
        if len(records) >= target_count:
            break
        url = f"https://modelscope.cn/datasets/evalscope/KeSpeech/resolve/master/data/test-0000{shard_idx}-of-00008.parquet"
        with fs.open(url, "rb") as f:
            pf = pq.ParquetFile(f)
            for rg_idx in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg_idx, columns=["ID", "Text", "Dialect", "WavPath", "audio"])
                data = tbl.to_pydict()
                for uid, text, dialect, wav_path, audio_cell in zip(
                    data["ID"], data["Text"], data["Dialect"], data["WavPath"], data["audio"]
                ):
                    if dialect == "Mandarin" or dialect not in KESPEECH_DIALECT_MAP:
                        continue
                    lang_code = KESPEECH_DIALECT_MAP[dialect]
                    if dialect_counts.get(lang_code, 0) >= per_dialect_cap:
                        continue
                    raw_bytes = extract_audio_bytes_from_pq_cell(audio_cell)
                    if not raw_bytes:
                        continue
                    path_parts = str(wav_path).split("/")
                    spk = f"ke_{path_parts[1]}" if len(path_parts) >= 2 else f"ke_{uid}"
                    rec = process_and_save_clip(
                        raw_bytes=raw_bytes,
                        raw_text=str(text),
                        speaker=spk,
                        language=lang_code,
                        sample_id=f"{lang_code}_{dialect_counts.get(lang_code, 0):05d}",
                        source_name=f"ModelScope/KeSpeech/{dialect}",
                        out_root=out_root,
                        min_orig_sr=16000,
                    )
                    if rec is not None:
                        records.append(rec)
                        dialect_counts[lang_code] = dialect_counts.get(lang_code, 0) + 1
                        pbar.update(1)
                        if len(records) >= target_count:
                            break
                if len(records) >= target_count:
                    break
    pbar.close()
    if shard_state is not None:
        shard_state[lang] = shard_idx
    return records


def compute_mel_stats(records: List[Dict[str, Any]], out_root: Path, max_files: int = 400) -> Dict[str, float]:
    """Estimate global Log-Mel mean and std across cleaned clips for Stage 1 normalization."""
    cfg = AudioConfig(sample_rate=TARGET_SR)
    frontend = AudioFrontend(cfg)
    subset = records[:max_files] if len(records) <= max_files else [
        records[i] for i in np.linspace(0, len(records) - 1, max_files, dtype=int)
    ]
    total_sum = 0.0
    total_sq = 0.0
    total_elems = 0
    for rec in tqdm(subset, desc="Computing Mel stats", unit="clip"):
        _, mel = frontend.extract_from_file(out_root / rec["audio"], apply_norm=False)
        vals = mel.double()
        total_sum += float(vals.sum().item())
        total_sq += float((vals * vals).sum().item())
        total_elems += vals.numel()

    mean = total_sum / max(1, total_elems)
    var = max(1e-6, total_sq / max(1, total_elems) - mean * mean)
    return {"mel_mean": round(mean, 6), "mel_std": round(float(np.sqrt(var)), 6)}


def allocate_counts(mode: str, total: int) -> Dict[str, int]:
    """Compute exact per-language sample counts for Mode A (zh only) or Mode B (multilingual)."""
    if mode.upper() == "A":
        return {"zh": total}
    counts: Dict[str, int] = {}
    allocated = 0
    keys = list(MODE_B_RATIOS.keys())
    for k in keys[:-1]:
        n = int(round(total * MODE_B_RATIOS[k]))
        counts[k] = n
        allocated += n
    counts[keys[-1]] = max(0, total - allocated)
    return counts


def write_dataset_stats(all_records: List[Dict[str, Any]], out_root: Path) -> Dict[str, Any]:
    """Compute mel_stats.json and stats.json for an existing list of manifest records."""
    mel_stats = compute_mel_stats(all_records, out_root) if all_records else {"mel_mean": 0.0, "mel_std": 1.0}
    (out_root / "mel_stats.json").write_text(json.dumps(mel_stats, indent=2), encoding="utf-8")

    by_lang: Dict[str, Dict[str, Any]] = {}
    for rec in all_records:
        lg = rec["language"]
        entry = by_lang.setdefault(lg, {"count": 0, "hours": 0.0, "speakers": set()})
        entry["count"] += 1
        entry["hours"] += rec["duration"] / 3600.0
        entry["speakers"].add(rec["speaker"])

    summary = {
        "total_clips": len(all_records),
        "total_hours": round(sum(v["hours"] for v in by_lang.values()), 3),
        "mel_stats": mel_stats,
        "by_language": {
            k: {"count": v["count"], "hours": round(v["hours"], 3), "speakers": len(v["speakers"])}
            for k, v in sorted(by_lang.items())
        },
    }
    (out_root / "stats.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    project_root = find_project_root(Path(__file__))
    parser = argparse.ArgumentParser(description="Download, clean, and prepare JEPA-TTS dataset manifest.")
    parser.add_argument("--mode", choices=["A", "B"], default="B", help="A=Mandarin only, B=Multilingual+Dialects")
    parser.add_argument("--total", type=int, default=3000, help="Total number of cleaned clips to collect")
    parser.add_argument(
        "--out-dir",
        type=str,
        default="dataset",
        help="Output dataset dir (relative paths always resolve inside project root)",
    )
    parser.add_argument(
        "--recompute-stats",
        action="store_true",
        help="Skip downloading and recompute mel_stats.json / stats.json from existing manifest.jsonl",
    )
    args = parser.parse_args()

    out_root = resolve_project_path(args.out_dir, project_root=project_root)
    print(f"[Project Root] {project_root}")
    print(f"[Dataset Dir]  {out_root}")
    manifest_path = out_root / "manifest.jsonl"

    if args.recompute_stats:
        if not manifest_path.exists():
            raise FileNotFoundError(f"Cannot recompute stats: {manifest_path} does not exist.")
        all_records = [
            json.loads(line)
            for line in manifest_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        print(f"Recomputing Mel & dataset stats from {len(all_records)} existing records...")
        summary = write_dataset_stats(all_records, out_root)
        print("\n=== Recomputed Dataset Statistics ===")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return

    tmp_dir = out_root / "_tmp"
    out_root.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    counts = allocate_counts(args.mode, args.total)
    print(f"Target allocation (mode={args.mode}, total={args.total}): {counts}")

    shard_cursor: Dict[str, int] = {}
    all_records: List[Dict[str, Any]] = []
    zh_records = collect_emilia("zh", counts.get("zh", 0), out_root, shard_state=shard_cursor)
    en_records = collect_emilia("en", counts.get("en", 0), out_root, shard_state=shard_cursor)
    all_records.extend(zh_records)
    all_records.extend(en_records)
    if counts.get("ja", 0) > 0:
        all_records.extend(collect_emilia("ja", counts["ja"], out_root))
    if counts.get("ko", 0) > 0:
        all_records.extend(collect_emilia("ko", counts["ko"], out_root))
    if counts.get("yue", 0) > 0:
        all_records.extend(collect_cantonese(counts["yue"], out_root, tmp_dir))
    if counts.get("nan", 0) > 0:
        all_records.extend(collect_minnan(counts["nan"], out_root))
    if counts.get("wuu", 0) > 0:
        all_records.extend(collect_wu(counts["wuu"], out_root, tmp_dir))
    if counts.get("ke_dialect", 0) > 0:
        all_records.extend(collect_kespeech_dialects(counts["ke_dialect"], out_root))

    # Top up remaining quota from later Emilia shards if finite dialect corpora exhausted early
    shortfall = max(0, args.total - len(all_records))
    if shortfall > 0:
        zh_next = shard_cursor.get("zh", 20)
        en_next = shard_cursor.get("en", 20)
        print(
            f"Dialect corpora yielded {len(all_records)}/{args.total}; "
            f"topping up {shortfall} clips from Emilia (zh_shard>={zh_next}, en_shard>={en_next})..."
        )
        if args.mode == "A":
            all_records.extend(collect_emilia("zh", shortfall, out_root, start_shard=zh_next, id_offset=len(zh_records)))
        else:
            zh_add = int(round(shortfall * 0.6))
            en_add = shortfall - zh_add
            all_records.extend(collect_emilia("zh", zh_add, out_root, start_shard=zh_next, id_offset=len(zh_records)))
            all_records.extend(collect_emilia("en", en_add, out_root, start_shard=en_next, id_offset=len(en_records)))

    shutil.rmtree(tmp_dir, ignore_errors=True)

    with open(manifest_path, "w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = write_dataset_stats(all_records, out_root)
    print("\n=== Dataset Preparation Summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
