"""Minimal ``.env`` loader for local runs.

The auditor reads provider keys from the process environment. This helper
lets a local checkout keep them in an untracked ``.env`` file without adding
a runtime dependency.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional


def find_env_file(start: Optional[Path] = None) -> Optional[Path]:
    """Return the nearest ``.env`` from *start* upward, if one exists."""
    current = (start or Path.cwd()).resolve()
    for directory in (current, *current.parents):
        candidate = directory / ".env"
        if candidate.is_file():
            return candidate
    return None


def load_env(
    path: Optional[str | Path] = None,
    *,
    override: bool = False,
) -> Optional[Path]:
    """Load ``KEY=value`` pairs from a ``.env`` file into ``os.environ``.

    Existing environment variables win unless ``override`` is true, so a
    shell export or CI secret always takes precedence over the local file.
    Returns the path that was loaded, or ``None`` when no file was found.
    """
    env_path = Path(path).expanduser() if path else find_env_file()
    if env_path is None or not env_path.is_file():
        return None

    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if not key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].strip()
        if override or key not in os.environ:
            os.environ[key] = value
    return env_path
