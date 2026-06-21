"""Download manifest helpers."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_files(root: Path, paths: list[Path]) -> dict[str, str]:
    hashes: dict[str, str] = {}
    resolved_root = root.resolve()
    for path in paths:
        if path.exists() and path.is_file():
            resolved_path = path.resolve()
            try:
                key = resolved_path.relative_to(resolved_root).as_posix()
            except ValueError:
                key = resolved_path.name
            hashes[key] = sha256_file(resolved_path)
    return hashes


def current_git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return None
    commit = result.stdout.strip()
    return commit or None


def retrieved_at_utc() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def write_json(path: Path, payload: dict[str, Any] | list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def public_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    """Return a sanitized manifest without local absolute paths or usernames."""

    sensitive_keys = {"local_paths", "failures_path"}
    public: dict[str, Any] = {}
    for key, value in manifest.items():
        if key in sensitive_keys:
            continue
        if isinstance(value, str) and _looks_like_absolute_path(value):
            continue
        public[key] = value
    return public


def _looks_like_absolute_path(value: str) -> bool:
    return value.startswith("/") or (len(value) >= 3 and value[1:3] == ":\\")
