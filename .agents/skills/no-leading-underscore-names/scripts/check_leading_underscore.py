"""AST checker ensuring no Python function or class name starts with a leading underscore."""

import argparse
import ast
from pathlib import Path
import sys
from typing import List, Tuple

SKIP_DIRS = {".venv", "__pycache__", ".git", "dataset", "checkpoints", "outputs", "cache"}


def is_dunder_name(name: str) -> bool:
    """Return True for Python magic dunder names like __init__ or __len__."""
    return len(name) >= 5 and name.startswith("__") and name.endswith("__")


def check_file(path: Path) -> List[Tuple[int, str, str]]:
    """Parse one Python file via AST and return (line, kind, name) violations."""
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    violations: List[Tuple[int, str, str]] = []

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("_") and not is_dunder_name(node.name):
                violations.append((node.lineno, "function", node.name))
        elif isinstance(node, ast.ClassDef):
            if node.name.startswith("_"):
                violations.append((node.lineno, "class", node.name))

    return sorted(violations, key=lambda item: item[0])


def scan_workspace(root: Path) -> int:
    """Scan all project Python files and report any leading-underscore definitions."""
    all_violations: List[Tuple[Path, int, str, str]] = []
    for py_file in sorted(root.rglob("*.py")):
        if any(part in SKIP_DIRS for part in py_file.relative_to(root).parts):
            continue
        for lineno, kind, name in check_file(py_file):
            all_violations.append((py_file.relative_to(root), lineno, kind, name))

    if all_violations:
        for rel_path, lineno, kind, name in all_violations:
            print(f"VIOLATION: {rel_path}:{lineno} -> {kind} '{name}' starts with '_'")
        print(f"FAILED: {len(all_violations)} violation(s) found.")
        return 1

    print("OK: 0 violations (no functions or classes start with '_').")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Check that no Python function or class starts with '_'.")
    parser.add_argument("--root", type=str, default=".", help="Workspace root directory to scan")
    args = parser.parse_args()
    sys.exit(scan_workspace(Path(args.root).resolve()))


if __name__ == "__main__":
    main()
