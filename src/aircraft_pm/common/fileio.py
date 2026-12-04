"""File writes that are safe to repeat and to interrupt."""

from __future__ import annotations

import os
from pathlib import Path


def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    """Write `text` to a temporary sibling file, then rename it over `path`.

    Overwriting in place fails on some bind mounts (Docker Desktop on macOS) when
    the file already exists. Renaming also means an interrupted write never leaves
    a truncated file under the final name.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding=encoding)
    os.replace(tmp, path)
