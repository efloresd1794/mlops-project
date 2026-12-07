"""Source revision for traceability: the Git commit the code was run from.

Records a short commit SHA, with a `+dirty` suffix when tracked files have
uncommitted changes. Outside a Git checkout (for example inside the API image,
which excludes `.git`), it returns a fixed marker instead of failing.
"""

from __future__ import annotations

import os
import subprocess
from functools import lru_cache
from pathlib import Path

UNVERSIONED = "unversioned (no git repository)"
_REPO_ROOT = Path(__file__).resolve().parents[3]
_GIT_TIMEOUT_SECONDS = 5


def _git(*args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(_REPO_ROOT), *args],
        capture_output=True,
        text=True,
        check=True,
        timeout=_GIT_TIMEOUT_SECONDS,
    )
    return result.stdout.strip()


@lru_cache(maxsize=1)
def code_revision() -> str:
    # make passes the commit in through the environment (containers have no .git).
    injected = os.environ.get("AIRCRAFT_PM_CODE_REVISION", "").strip()
    if injected:
        return injected
    try:
        sha = _git("rev-parse", "--short=12", "HEAD")
        dirty = _git("status", "--porcelain", "--untracked-files=no")
    except (OSError, subprocess.SubprocessError):
        return UNVERSIONED
    if not sha:
        return UNVERSIONED
    return f"{sha}+dirty" if dirty else sha
