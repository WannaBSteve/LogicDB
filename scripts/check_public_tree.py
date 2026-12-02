#!/usr/bin/env python3
"""Reject machine-specific paths and unrelated generated files."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP = {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache"}
TEXT_SUFFIXES = {
    ".py",
    ".md",
    ".json",
    ".jsonl",
    ".csv",
    ".toml",
    ".yaml",
    ".yml",
    ".sh",
    ".txt",
}
FORBIDDEN = [
    re.compile(r"/data\d+/[a-z][A-Za-z0-9_.-]*/"),
    re.compile(r"/home/[A-Za-z0-9_.-]+/"),
]
FORBIDDEN_SUFFIXES = {".tex", ".pdf", ".aux", ".bbl", ".blg"}


def main() -> int:
    failures = []
    for path in ROOT.rglob("*"):
        if not path.is_file() or any(part in SKIP for part in path.parts):
            continue
        if path.resolve() == Path(__file__).resolve():
            continue
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            failures.append(f"unsupported document artifact: {path.relative_to(ROOT)}")
            continue
        if path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for pattern in FORBIDDEN:
            if pattern.search(text):
                failures.append(f"{path.relative_to(ROOT)} matches {pattern.pattern}")
    if failures:
        print("\n".join(failures))
        return 1
    print("public tree check passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
