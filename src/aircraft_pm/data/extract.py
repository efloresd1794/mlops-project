"""Safe extraction of the C-MAPSS archive, including the nested CMAPSSData.zip."""

from __future__ import annotations

import io
import os
import zipfile
from pathlib import Path, PurePosixPath

NESTED_ARCHIVE_NAME = "CMAPSSData.zip"
MAX_MEMBER_BYTES = 200 * 1024 * 1024  # guard against zip bombs; real files are < 10 MB


class UnsafeArchiveError(RuntimeError):
    """Raised when an archive member would escape the destination directory."""


def _safe_member_path(name: str) -> PurePosixPath:
    member = PurePosixPath(name.replace("\\", "/"))
    if member.is_absolute() or ".." in member.parts or not member.parts:
        raise UnsafeArchiveError(f"Unsafe archive member path: {name!r}")
    return member


def extract_archive(archive: Path, destination: Path) -> list[str]:
    """Extract `archive` into `destination` and return the extracted file names.

    Rejects absolute paths, parent-directory segments, and oversized members.
    A nested `CMAPSSData.zip` member is extracted into the same destination.
    """
    destination.mkdir(parents=True, exist_ok=True)
    extracted: list[str] = []
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            member = _safe_member_path(info.filename)
            if info.file_size > MAX_MEMBER_BYTES:
                raise UnsafeArchiveError(f"Archive member too large: {info.filename!r}")
            if member.name == NESTED_ARCHIVE_NAME:
                with zf.open(info) as handle:
                    nested = io.BytesIO(handle.read())
                nested_names = _extract_zip_fileobj(nested, destination)
                extracted.extend(nested_names)
                continue
            target = destination / member.name  # flatten: C-MAPSS files are top-level
            _write_member(zf, info, target)
            extracted.append(member.name)
    return sorted(extracted)


def _write_member(zf: zipfile.ZipFile, info: zipfile.ZipInfo, target: Path) -> None:
    """Write via a temporary file, then rename into place.

    Writing in place fails on some bind mounts (Docker Desktop on macOS) when the
    target already exists. Renaming is also atomic, so an interrupted extraction
    never leaves a half-written file under the final name.
    """
    tmp = target.with_name(target.name + ".tmp")
    with zf.open(info) as src, tmp.open("wb") as dst:
        dst.write(src.read())
    os.replace(tmp, target)


def _extract_zip_fileobj(fileobj: io.BytesIO, destination: Path) -> list[str]:
    names: list[str] = []
    with zipfile.ZipFile(fileobj) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            member = _safe_member_path(info.filename)
            if info.file_size > MAX_MEMBER_BYTES:
                raise UnsafeArchiveError(f"Archive member too large: {info.filename!r}")
            target = destination / member.name
            _write_member(zf, info, target)
            names.append(member.name)
    return names
