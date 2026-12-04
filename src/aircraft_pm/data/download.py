"""Download archives with timeouts, atomic writes, and checksum verification."""

from __future__ import annotations

import hashlib
import os
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

CHUNK_SIZE = 1024 * 1024
DEFAULT_TIMEOUT_SECONDS = 60


class ChecksumMismatchError(RuntimeError):
    """Raised when a downloaded file does not match its trusted checksum."""


@dataclass(frozen=True)
class FileDigest:
    size_bytes: int
    md5: str
    sha256: str


def compute_digests(path: Path) -> FileDigest:
    """Compute size, MD5, and SHA-256 of a file in streaming chunks."""
    md5 = hashlib.md5(usedforsecurity=False)
    sha256 = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK_SIZE):
            md5.update(chunk)
            sha256.update(chunk)
            size += len(chunk)
    return FileDigest(size_bytes=size, md5=md5.hexdigest(), sha256=sha256.hexdigest())


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def download_file(
    url: str,
    destination: Path,
    *,
    expected_md5: str,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> FileDigest:
    """Download `url` to `destination` and verify its MD5.

    The payload is written to a `.part` file and renamed only after the checksum
    matches, so an interrupted or corrupt download never replaces a good file.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    request = urllib.request.Request(
        url, headers={"User-Agent": "aircraft-pm-data/0.1"}
    )
    try:
        with (
            urllib.request.urlopen(request, timeout=timeout) as response,
            partial.open("wb") as handle,
        ):
            while chunk := response.read(CHUNK_SIZE):
                handle.write(chunk)
        digest = compute_digests(partial)
        if digest.md5 != expected_md5:
            raise ChecksumMismatchError(
                f"MD5 mismatch for {destination.name}: expected {expected_md5}, "
                f"got {digest.md5}"
            )
        os.replace(partial, destination)
    finally:
        partial.unlink(missing_ok=True)
    return digest
