"""Run environment snapshot stored in run reports (best effort, additive).

Recorded under ``report["environment"]``. Older reports without this key
still load: no loader requires it. Every lookup is best effort; anything
that cannot be determined is ``None`` instead of an error.
"""

from __future__ import annotations

import platform
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

KEY_LIBRARIES = ("numpy", "torch", "scikit-learn", "pandas", "pyarrow")


def _version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def git_commit(directory: str | Path | None = None) -> str | None:
    """Current git commit hash of ``directory`` (default: this package)."""
    cwd = Path(directory) if directory is not None else Path(__file__).resolve().parent
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commit = result.stdout.strip()
    if result.returncode != 0 or len(commit) not in (40, 64):
        return None
    return commit


def environment_info(directory: str | Path | None = None) -> dict[str, object]:
    """Python, platform, key library versions and git commit (or None)."""
    return {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "libraries": {name: _version(name) for name in KEY_LIBRARIES},
        "git_commit": git_commit(directory),
    }
