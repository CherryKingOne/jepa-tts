"""Dynamic project root discovery, path resolution, and version-prefixed artifact helpers."""

from pathlib import Path
import re
from typing import Iterable, Optional, Tuple


VERSION_NUM_RE = re.compile(r"^v(\d+)(?:_|$)", re.IGNORECASE)


def find_project_root(start: Optional[Path] = None) -> Path:
    """Walk upward from start (or this file) to locate the repository root containing pyproject.toml."""
    cur = (start or Path(__file__)).resolve()
    if cur.is_file():
        cur = cur.parent
    for candidate in [cur, *cur.parents]:
        if (candidate / "pyproject.toml").is_file() and (candidate / "configs").is_dir():
            return candidate
    return Path(__file__).resolve().parent.parent


def resolve_project_path(
    raw_path: str | Path,
    project_root: Optional[Path] = None,
    prefer_existing_cwd: bool = False,
) -> Path:
    """Resolve a path relative to project_root (or existing CWD file if requested)."""
    p = Path(raw_path)
    if p.is_absolute():
        return p
    if prefer_existing_cwd:
        cwd_candidate = (Path.cwd() / p).resolve()
        if cwd_candidate.exists():
            return cwd_candidate
    root = project_root or find_project_root()
    return (root / p).resolve()


def normalize_version_tag(version: Optional[str]) -> str:
    """Normalize a version tag ('2' -> 'v2', 'v3' -> 'v3'); return '' for empty/'none'."""
    if not version:
        return ""
    clean = version.strip().strip("/\\").replace(" ", "_")
    if not clean or clean.lower() in {"none", "off", "false"}:
        return ""
    if clean.isdigit():
        return f"v{clean}"
    if clean[0] in {"v", "V"} and clean[1:].isdigit():
        return f"v{clean[1:]}"
    return clean


def apply_version_prefix(name: str, tag: str) -> str:
    """Prepend '<tag>_' to a filename or directory name if not already prefixed."""
    if not tag:
        return name
    prefix = f"{tag}_"
    return name if name.startswith(prefix) else f"{prefix}{name}"


def resolve_versioned_dir(base_dir: Path, tag: str) -> Path:
    """Return '<parent>/<tag>_<dirname>' when tag is non-empty, else base_dir."""
    if not tag:
        return base_dir
    return base_dir.parent / apply_version_prefix(base_dir.name, tag)


def resolve_versioned_file(path: Path, tag: str, prefix_dir: bool = False) -> Path:
    """Apply '<tag>_' prefix to filename and optionally its parent folder."""
    if not tag:
        return path
    parent = resolve_versioned_dir(path.parent, tag) if prefix_dir else path.parent
    return parent / apply_version_prefix(path.name, tag)


def extract_version_number(name: str) -> Optional[int]:
    """Parse leading integer N from 'vN_*' names, else None."""
    match = VERSION_NUM_RE.match(name)
    return int(match.group(1)) if match else None


def pick_next_version(
    version_arg: Optional[str],
    search_roots: Iterable[Path],
    match_suffixes: Iterable[str] = (),
) -> str:
    """Resolve explicit version tag or auto-increment next 'vN' across existing folders/files."""
    if version_arg and version_arg.strip().lower() != "auto":
        return normalize_version_tag(version_arg)

    max_n = 0
    suffixes = tuple(match_suffixes)
    for root in search_roots:
        if not root.exists():
            continue
        for entry in root.iterdir():
            num = extract_version_number(entry.name)
            if num is None:
                continue
            if not suffixes or any(entry.name.endswith(sfx) or sfx in entry.name for sfx in suffixes):
                max_n = max(max_n, num)
    return f"v{max_n + 1}"


def find_latest_version_ckpt(
    default_ckpt_path: Path,
    requested_version: Optional[str] = None,
) -> Tuple[Path, str]:
    """Locate the matching versioned checkpoint (explicit or latest vN), falling back to unversioned."""
    ckpt_name = default_ckpt_path.name
    stage_dir = default_ckpt_path.parent
    ckpt_root = stage_dir.parent

    if requested_version and requested_version.strip().lower() not in {"", "auto"}:
        tag = normalize_version_tag(requested_version)
        candidate = resolve_versioned_file(default_ckpt_path, tag, prefix_dir=True)
        if candidate.is_file():
            return candidate, tag
        if default_ckpt_path.is_file():
            return default_ckpt_path, tag
        return candidate, tag

    candidates = []
    if ckpt_root.exists():
        for entry in ckpt_root.iterdir():
            if not entry.is_dir():
                continue
            num = extract_version_number(entry.name)
            if num is not None and entry.name.endswith(f"_{stage_dir.name}"):
                tag = f"v{num}"
                cand = entry / apply_version_prefix(ckpt_name, tag)
                if not cand.is_file():
                    cand = entry / ckpt_name
                if cand.is_file():
                    candidates.append((num, cand, tag))
    if candidates:
        candidates.sort(key=lambda item: item[0], reverse=True)
        _, best_path, best_tag = candidates[0]
        return best_path, best_tag

    if default_ckpt_path.is_file():
        return default_ckpt_path, ""
    return default_ckpt_path, ""
