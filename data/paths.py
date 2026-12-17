"""Dynamic project root discovery and path resolution independent of working directory."""

from pathlib import Path
from typing import Optional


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
