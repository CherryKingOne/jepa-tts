"""Download, clean (5-gate filter), normalize (24kHz mono WAV), and build dataset/manifest.jsonl.

Supports any --total scale (default: 150000 for formal GPU training; e.g. --total 3000 for quick local dev):
  - Mode A: Mandarin-only (100% zh)
  - Mode B: Multilingual + Chinese Dialects (target split before dialect ceiling top-up):
      zh 35% + en 25% + ja 12% + ko 8% + dialects 20% (yue 6%, wuu 4%, nan 4%, KeSpeech subdialects 6%)
      * Note for 150,000 clips: open-source dialect ceilings yield ~22k-27k clean clips (~15-18%);
        any remaining dialect shortfall is automatically topped up via 60% zh / 40% en from untouched Emilia shards.

Features ModelScope high-speed streaming/downloads, retry backoff, atomic partial downloads,
Emilia -> Emilia-YODAS fallback (critical for KO/JA at 150k), and per-shard incremental checkpointing & auto-resume.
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
import time
import zipfile
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pyarrow.parquet as pq
import requests
from requests.adapters import HTTPAdapter
import soundfile as sf
import torch
import torchaudio
from tqdm import tqdm
from urllib3.util.retry import Retry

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


def build_http_session() -> requests.Session:
    """Create a resilient HTTP session with exponential backoff retries for transient ModelScope drops."""
    session = requests.Session()
    retry = Retry(
        total=5,
        connect=5,
        read=5,
        backoff_factor=1.2,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "HEAD"],
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def stream_download_file(
    url: str,
    dest: Path,
    desc: str,
    session: Optional[requests.Session] = None,
    max_attempts: int = 4,
) -> Path:
    """Download file atomically via .part staging and Content-Length verification so aborted files never poison cache."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest

    sess = session or build_http_session()
    part_path = dest.with_name(dest.name + ".part")
    last_err: Optional[Exception] = None

    for attempt in range(1, max_attempts + 1):
        part_path.unlink(missing_ok=True)
        try:
            with sess.get(url, stream=True, timeout=(15, 90)) as r:
                r.raise_for_status()
                total = int(r.headers.get("Content-Length", 0) or 0)
                written = 0
                with open(part_path, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=desc) as pbar:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
                            written += len(chunk)
                            pbar.update(len(chunk))
                if total > 0 and written != total:
                    raise IOError(f"Incomplete download for {dest.name}: got {written}/{total} bytes")
            part_path.replace(dest)
            return dest
        except Exception as exc:
            last_err = exc
            part_path.unlink(missing_ok=True)
            if attempt < max_attempts:
                wait_sec = min(15.0, 2.0 * attempt)
                print(f"[Retry {attempt}/{max_attempts}] Download failed for {dest.name} ({exc}); retrying in {wait_sec:.0f}s...")
                time.sleep(wait_sec)

    raise RuntimeError(f"Failed to download {url} after {max_attempts} attempts: {last_err}")


def collect_emilia(
    lang: str,
    target_count: int,
    out_root: Path,
    start_shard: int = 0,
    max_shards: int = 1500,
    id_offset: int = 0,
    shard_state: Optional[Dict[str, int]] = None,
    prefixes: Tuple[str, ...] = ("Emilia", "Emilia-YODAS"),
    on_shard_commit: Optional[Callable[[List[Dict[str, Any]], Dict[str, int]], None]] = None,
    session: Optional[requests.Session] = None,
) -> List[Dict[str, Any]]:
    """Stream Emilia & Emilia-YODAS tar shards directly over HTTP with per-shard retry and commit hooks."""
    if target_count <= 0:
        return []
    lang_upper = lang.upper()
    sess = session or build_http_session()
    records: List[Dict[str, Any]] = []
    pbar = tqdm(total=target_count, desc=f"Emilia [{lang}]", unit="clip")

    for prefix in prefixes:
        if len(records) >= target_count:
            break
        cursor_key = f"{lang}:{prefix}"
        if shard_state is not None and cursor_key in shard_state:
            shard_idx = int(shard_state[cursor_key])
        elif prefix == "Emilia":
            shard_idx = int(start_shard)
        else:
            shard_idx = 0

        limit_idx = shard_idx + max_shards
        while len(records) < target_count and shard_idx < limit_idx:
            shard_name = f"{lang_upper}-B{shard_idx:06d}.tar"
            url = f"https://modelscope.cn/datasets/modelscope/Emilia-Dataset/resolve/master/{prefix}/{lang_upper}/{shard_name}"

            shard_records: List[Dict[str, Any]] = []
            stop_prefix = False
            shard_ok = False
            base_num = id_offset + len(records)

            for attempt in range(1, 5):
                shard_records = []
                pending_meta: Dict[str, dict] = {}
                r = None
                try:
                    r = sess.get(url, stream=True, timeout=(15, 90))
                    if r.status_code == 404:
                        stop_prefix = True
                        break
                    if r.status_code != 200:
                        raise IOError(f"HTTP {r.status_code}")
                    r.raw.decode_content = True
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
                                clip_num = base_num + len(shard_records)
                                idx_str = f"{lang}_{clip_num:06d}" if clip_num >= 100000 else f"{lang}_{clip_num:05d}"
                                rec = process_and_save_clip(
                                    raw_bytes=raw_bytes,
                                    raw_text=meta.get("text", ""),
                                    speaker=str(meta.get("speaker") or f"emilia_{lang}_unk"),
                                    language=lang,
                                    sample_id=idx_str,
                                    source_name=f"{prefix}/{shard_name}",
                                    out_root=out_root,
                                    dnsmos=meta.get("dnsmos"),
                                    min_dnsmos=2.9,
                                    min_orig_sr=24000,
                                )
                                if rec is not None:
                                    shard_records.append(rec)
                                    if len(records) + len(shard_records) >= target_count:
                                        break
                    shard_ok = True
                    break
                except Exception as exc:
                    if attempt < 4:
                        wait_sec = min(15.0, 2.0 * attempt)
                        print(f"\n[Emilia {lang} Retry {attempt}/4] {prefix}/{shard_name} failed ({exc}); retrying in {wait_sec:.0f}s...")
                        time.sleep(wait_sec)
                    else:
                        print(f"\n[Emilia {lang} Skip] Skipping {prefix}/{shard_name} after 4 failures: {exc}")
                finally:
                    if r is not None:
                        r.close()

            if stop_prefix:
                if shard_state is not None:
                    shard_state[cursor_key] = shard_idx
                break

            shard_idx += 1
            if shard_state is not None:
                shard_state[cursor_key] = shard_idx
            if shard_ok and shard_records:
                records.extend(shard_records)
                pbar.update(len(shard_records))
                if on_shard_commit is not None and shard_state is not None:
                    on_shard_commit(shard_records, shard_state)

    pbar.close()
    return records


def collect_cantonese(
    target_count: int,
    out_root: Path,
    tmp_dir: Path,
    session: Optional[requests.Session] = None,
) -> List[Dict[str, Any]]:
    """Download CommonVoice Cantonese-CHS splits (trainsets + devsets + testsets) up to target_count."""
    if target_count <= 0:
        return []
    sess = session or build_http_session()
    base = "https://modelscope.cn/datasets/modelscope/speech_asr_commonvoice_cantonese-CHS_trainsets/resolve/master"
    records: List[Dict[str, Any]] = []
    seen_files: set[str] = set()
    pbar = tqdm(total=target_count, desc="Cantonese [yue]", unit="clip")

    for split in ("trainsets", "devsets", "testsets"):
        if len(records) >= target_count:
            break
        csv_resp = sess.get(f"{base}/speech_asr_commonvoice_cantonese-CHS_{split}.csv", timeout=30)
        csv_resp.raise_for_status()
        rows = list(csv.DictReader(io.StringIO(csv_resp.content.decode("utf-8"))))
        text_by_file = {row["Audio:FILE"]: row["Text:LABEL"] for row in rows}
        text_by_name = {Path(row["Audio:FILE"]).name: row["Text:LABEL"] for row in rows}

        zip_path = stream_download_file(
            f"{base}/speech_asr_commonvoice_cantonese-CHS_{split}.zip",
            tmp_dir / f"cv_yue_{split}.zip",
            desc=f"Download CV-Cantonese ({split})",
            session=sess,
        )
        with zipfile.ZipFile(zip_path, "r") as zf:
            for idx, info in enumerate(zf.infolist()):
                if info.is_dir():
                    continue
                fname = info.filename
                clip_key = Path(fname).name
                if clip_key in seen_files:
                    continue
                text = text_by_file.get(fname) or text_by_name.get(clip_key)
                if not text:
                    continue
                seen_files.add(clip_key)
                raw_bytes = zf.read(info)
                rec = process_and_save_clip(
                    raw_bytes=raw_bytes,
                    raw_text=text,
                    speaker=f"yue_cv_{split}_{idx:05d}",
                    language="yue",
                    sample_id=f"yue_{len(records):05d}",
                    source_name=f"ModelScope/CV-Cantonese-CHS/{split}",
                    out_root=out_root,
                    min_orig_sr=16000,
                )
                if rec is not None:
                    records.append(rec)
                    pbar.update(1)
                    if len(records) >= target_count:
                        break
        zip_path.unlink(missing_ok=True)

    pbar.close()
    return records


def collect_minnan(
    target_count: int,
    out_root: Path,
    session: Optional[requests.Session] = None,
) -> List[Dict[str, Any]]:
    """Stream Taiwanese Minnan CommonVoice Corpus tar.gz archives (newest first) with deduplication."""
    if target_count <= 0:
        return []
    sess = session or build_http_session()
    shards = [
        "Corpus-20.0.tar.gz",
        "Corpus-18.0.tar.gz",
        "Corpus-16.1.tar.gz",
        "Corpus-14.0.tar.gz",
        "Corpus-12.0.tar.gz",
        "Corpus-10.0.tar.gz",
    ]
    records: List[Dict[str, Any]] = []
    seen_clips: set[str] = set()
    pbar = tqdm(total=target_count, desc="Minnan [nan]", unit="clip")

    for shard in shards:
        if len(records) >= target_count:
            break
        url = f"https://modelscope.cn/datasets/pengzhendong/Common-Voice-Taiwanese-Minnan/resolve/master/{shard}"
        for attempt in range(1, 4):
            r = None
            meta_by_clip: Dict[str, Tuple[str, str]] = {}
            shard_recs: List[Dict[str, Any]] = []
            local_seen: set[str] = set()
            base_idx = len(records)
            try:
                r = sess.get(url, stream=True, timeout=(15, 90))
                if r.status_code == 404:
                    break
                if r.status_code != 200:
                    raise IOError(f"HTTP {r.status_code}")
                r.raw.decode_content = True
                with tarfile.open(fileobj=r.raw, mode="r|gz") as tf:
                    for member in tf:
                        if not member.isfile():
                            continue
                        if member.name.endswith(("validated.tsv", "train.tsv", "dev.tsv", "test.tsv")):
                            fobj = tf.extractfile(member)
                            if fobj is None:
                                continue
                            tsv_text = fobj.read().decode("utf-8", errors="replace")
                            for row in csv.DictReader(io.StringIO(tsv_text), delimiter="\t"):
                                clip_name = row.get("path", "")
                                try:
                                    down_votes = int(float(row.get("down_votes") or 0))
                                except (TypeError, ValueError):
                                    down_votes = 0
                                if clip_name and down_votes == 0 and clip_name not in meta_by_clip:
                                    spk = "nan_" + (row.get("client_id") or "unk")[:10]
                                    meta_by_clip[clip_name] = (row.get("sentence", ""), spk)
                        elif "/clips/" in member.name and member.name.endswith((".mp3", ".wav")):
                            clip_name = Path(member.name).name
                            if clip_name not in meta_by_clip or clip_name in seen_clips or clip_name in local_seen:
                                continue
                            local_seen.add(clip_name)
                            raw_text, spk = meta_by_clip[clip_name]
                            fobj = tf.extractfile(member)
                            if fobj is None:
                                continue
                            rec = process_and_save_clip(
                                raw_bytes=fobj.read(),
                                raw_text=raw_text,
                                speaker=spk,
                                language="nan",
                                sample_id=f"nan_{base_idx + len(shard_recs):05d}",
                                source_name=f"ModelScope/CV-Taiwanese-Minnan-{shard}",
                                out_root=out_root,
                                min_orig_sr=16000,
                            )
                            if rec is not None:
                                shard_recs.append(rec)
                                if base_idx + len(shard_recs) >= target_count:
                                    break
                seen_clips.update(local_seen)
                records.extend(shard_recs)
                pbar.update(len(shard_recs))
                break
            except Exception as exc:
                if attempt < 3:
                    wait_sec = 2.5 * attempt
                    print(f"\n[Minnan Retry {attempt}/3] {shard} failed ({exc}); retrying in {wait_sec:.0f}s...")
                    time.sleep(wait_sec)
                else:
                    print(f"\n[Minnan Skip] {shard} failed after 3 attempts: {exc}")
            finally:
                if r is not None:
                    r.close()

    pbar.close()
    return records


def extract_audio_bytes_from_pq_cell(cell: Any) -> Optional[bytes]:
    if isinstance(cell, dict):
        return cell.get("bytes")
    if isinstance(cell, (bytes, bytearray)):
        return bytes(cell)
    return None


def collect_wu(
    target_count: int,
    out_root: Path,
    tmp_dir: Path,
    session: Optional[requests.Session] = None,
) -> List[Dict[str, Any]]:
    """Download WenetSpeech-Wu-Bench asr.parquet, extract clean wuu clips, then delete parquet."""
    if target_count <= 0:
        return []
    url = "https://modelscope.cn/datasets/ASLP-lab/WenetSpeech-Wu-Bench/resolve/master/understanding/asr.parquet"
    pq_path = stream_download_file(url, tmp_dir / "wu_asr.parquet", desc="Download Wu-Bench asr.parquet", session=session)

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


def collect_kespeech_dialects(
    target_count: int,
    out_root: Path,
    tmp_dir: Path,
    session: Optional[requests.Session] = None,
) -> List[Dict[str, Any]]:
    """Download KeSpeech parquet shards via atomic HTTP download, balancing across Chinese subdialects."""
    if target_count <= 0:
        return []
    sess = session or build_http_session()
    records: List[Dict[str, Any]] = []
    per_dialect_cap = max(25, int(round(target_count * 0.30)))
    dialect_counts: Dict[str, int] = {}
    pbar = tqdm(total=target_count, desc="KeSpeech [subdialects]", unit="clip")

    for shard_idx in range(8):
        if len(records) >= target_count:
            break
        shard_name = f"test-0000{shard_idx}-of-00008.parquet"
        url = f"https://modelscope.cn/datasets/evalscope/KeSpeech/resolve/master/data/{shard_name}"
        pq_path = stream_download_file(
            url,
            tmp_dir / f"kespeech_{shard_name}",
            desc=f"Download KeSpeech ({shard_idx + 1}/8)",
            session=sess,
        )
        pf = pq.ParquetFile(pq_path)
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
        pq_path.unlink(missing_ok=True)

    pbar.close()
    return records


def compute_mel_stats(records: List[Dict[str, Any]], out_root: Path, max_files: int = 800) -> Dict[str, float]:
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

    total_clips = max(1, len(all_records))
    summary = {
        "total_clips": len(all_records),
        "total_hours": round(sum(v["hours"] for v in by_lang.values()), 3),
        "mel_stats": mel_stats,
        "by_language": {
            k: {
                "count": v["count"],
                "ratio_pct": round(100.0 * v["count"] / total_clips, 2),
                "hours": round(v["hours"], 3),
                "speakers": len(v["speakers"]),
            }
            for k, v in sorted(by_lang.items())
        },
    }
    (out_root / "stats.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def dedup_records_preserve_order(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Deduplicate manifest records by clip id while keeping insertion order."""
    seen: set[str] = set()
    unique: List[Dict[str, Any]] = []
    for rec in records:
        rid = str(rec.get("id", ""))
        if rid and rid not in seen:
            seen.add(rid)
            unique.append(rec)
    return unique


def load_prep_state(
    part_manifest: Path,
    state_path: Path,
    mode: str,
    total: int,
    overwrite: bool,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Load incremental shard progress if matching (mode, total) exists and overwrite is False."""
    fresh_state: Dict[str, Any] = {
        "mode": mode,
        "total": total,
        "completed_stages": [],
        "shard_cursor": {},
    }
    if overwrite or not part_manifest.is_file() or not state_path.is_file():
        part_manifest.unlink(missing_ok=True)
        state_path.unlink(missing_ok=True)
        return [], fresh_state

    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("mode") != mode or int(state.get("total", -1)) != total:
            part_manifest.unlink(missing_ok=True)
            state_path.unlink(missing_ok=True)
            return [], fresh_state
        records: List[Dict[str, Any]] = []
        for line in part_manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        records = dedup_records_preserve_order(records)
        state.setdefault("completed_stages", [])
        state.setdefault("shard_cursor", {})
        print(
            f"[Resume] Found {len(records)}/{total} already-cleaned clips | "
            f"completed={state['completed_stages']} | cursors={state['shard_cursor']}"
        )
        return records, state
    except Exception:
        part_manifest.unlink(missing_ok=True)
        state_path.unlink(missing_ok=True)
        return [], fresh_state


def append_records_and_save_state(
    new_records: List[Dict[str, Any]],
    part_manifest: Path,
    state_path: Path,
    state: Dict[str, Any],
) -> None:
    """Append newly committed records and atomically update checkpoint state."""
    if new_records:
        with open(part_manifest, "a", encoding="utf-8") as f:
            for rec in new_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp_state = state_path.with_suffix(".json.tmp")
    tmp_state.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_state.replace(state_path)


def main() -> None:
    project_root = find_project_root(Path(__file__))
    parser = argparse.ArgumentParser(description="Download, clean, and prepare JEPA-TTS dataset manifest.")
    parser.add_argument("--mode", choices=["A", "B"], default="B", help="A=Mandarin only, B=Multilingual+Dialects")
    parser.add_argument(
        "--total",
        type=int,
        default=150000,
        help="Total cleaned clips to collect (default: 150000 for GPU training; pass 3000 for quick local dev)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="dataset",
        help="Output dataset dir (relative paths always resolve inside project root)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Ignore any incomplete download checkpoint and restart from scratch",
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

    tmp_dir = out_root / "tmp_cache"
    part_manifest = out_root / "manifest.part.jsonl"
    state_path = out_root / "prep_state.json"
    out_root.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    counts = allocate_counts(args.mode, args.total)
    print(f"Target initial allocation (mode={args.mode}, total={args.total}): {counts}")
    if args.mode == "B" and args.total >= 50000:
        print(
            "Note: Dialect sources have finite open-source capacity (wuu <=~4.2k, nan <=~5k, yue <=~9k, "
            "ke_dialect <=~9k). Any dialect shortfall automatically tops up with 60% zh / 40% en from fresh Emilia shards."
        )

    session = build_http_session()
    all_records, state = load_prep_state(part_manifest, state_path, args.mode, args.total, overwrite=args.overwrite)
    completed: set[str] = set(state["completed_stages"])
    shard_cursor: Dict[str, int] = state["shard_cursor"]

    def count_lang(lang_code: str) -> int:
        return sum(1 for r in all_records if r.get("language") == lang_code)

    def commit_emilia_shard(shard_recs: List[Dict[str, Any]], cursors: Dict[str, int]) -> None:
        all_records.extend(shard_recs)
        state["shard_cursor"] = cursors
        append_records_and_save_state(shard_recs, part_manifest, state_path, state)

    # Primary Emilia languages (per-shard incremental commits)
    for lang in ("zh", "en", "ja", "ko"):
        target = counts.get(lang, 0)
        if target <= 0 or lang in completed:
            continue
        have = count_lang(lang)
        remaining = max(0, target - have)
        if remaining > 0:
            collect_emilia(
                lang=lang,
                target_count=remaining,
                out_root=out_root,
                id_offset=have,
                shard_state=shard_cursor,
                on_shard_commit=commit_emilia_shard,
                session=session,
            )
        completed.add(lang)
        state["completed_stages"] = sorted(completed)
        state["shard_cursor"] = shard_cursor
        append_records_and_save_state([], part_manifest, state_path, state)

    # Dialect sources (stage-level commits)
    dialect_jobs = [
        ("yue", lambda n: collect_cantonese(n, out_root, tmp_dir, session=session)),
        ("nan", lambda n: collect_minnan(n, out_root, session=session)),
        ("wuu", lambda n: collect_wu(n, out_root, tmp_dir, session=session)),
        ("ke_dialect", lambda n: collect_kespeech_dialects(n, out_root, tmp_dir, session=session)),
    ]
    for stage_key, runner in dialect_jobs:
        target = counts.get(stage_key, 0)
        if target <= 0 or stage_key in completed:
            continue
        stage_recs = runner(target)
        all_records.extend(stage_recs)
        completed.add(stage_key)
        state["completed_stages"] = sorted(completed)
        append_records_and_save_state(stage_recs, part_manifest, state_path, state)

    # Top up remaining quota from untouched Emilia shards if finite dialect corpora exhausted early
    all_records = dedup_records_preserve_order(all_records)
    shortfall = max(0, args.total - len(all_records))
    if shortfall > 0:
        print(
            f"\nDialect corpora yielded {len(all_records)}/{args.total}; "
            f"topping up {shortfall} clips from untouched Emilia shards (cursors={shard_cursor})..."
        )
        if args.mode == "A":
            have_zh = count_lang("zh")
            collect_emilia(
                lang="zh",
                target_count=shortfall,
                out_root=out_root,
                id_offset=have_zh,
                shard_state=shard_cursor,
                on_shard_commit=commit_emilia_shard,
                session=session,
            )
        else:
            zh_add = int(round(shortfall * 0.6))
            en_add = shortfall - zh_add
            have_zh = count_lang("zh")
            have_en = count_lang("en")
            if zh_add > 0:
                collect_emilia(
                    lang="zh",
                    target_count=zh_add,
                    out_root=out_root,
                    id_offset=have_zh,
                    shard_state=shard_cursor,
                    on_shard_commit=commit_emilia_shard,
                    session=session,
                )
            if en_add > 0:
                collect_emilia(
                    lang="en",
                    target_count=en_add,
                    out_root=out_root,
                    id_offset=have_en,
                    shard_state=shard_cursor,
                    on_shard_commit=commit_emilia_shard,
                    session=session,
                )

    all_records = dedup_records_preserve_order(all_records)[: args.total]
    shutil.rmtree(tmp_dir, ignore_errors=True)
    shutil.rmtree(out_root / "_tmp", ignore_errors=True)

    tmp_manifest = out_root / "manifest.jsonl.tmp"
    with open(tmp_manifest, "w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp_manifest.replace(manifest_path)
    part_manifest.unlink(missing_ok=True)
    state_path.unlink(missing_ok=True)

    summary = write_dataset_stats(all_records, out_root)
    print("\n=== Dataset Preparation Summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
