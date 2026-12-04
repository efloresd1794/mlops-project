"""Dataset ingestion: download (if needed), verify, extract, and write the manifest."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from aircraft_pm.data.download import (
    ChecksumMismatchError,
    compute_digests,
    download_file,
    utc_now_iso,
)
from aircraft_pm.data.extract import extract_archive
from aircraft_pm.data.manifest import build_manifest, write_manifest
from aircraft_pm.data.sources import CMAPSS_ARCHIVE, SUBSET_FILES

MANIFEST_NAME = "cmapss_manifest.json"


class IngestionError(RuntimeError):
    """Raised when the archive cannot be obtained or verified."""


@dataclass(frozen=True)
class IngestResult:
    downloaded: bool
    archive_sha256: str
    extracted_files: tuple[str, ...]
    manifest_path: Path


def archive_path(data_dir: Path) -> Path:
    return data_dir / "raw" / CMAPSS_ARCHIVE.name


def extract_dir(data_dir: Path) -> Path:
    return data_dir / "raw" / "cmapss"


def manifest_path(data_dir: Path) -> Path:
    return data_dir / "manifests" / MANIFEST_NAME


def is_present(data_dir: Path, subset: str = "FD001") -> bool:
    """True when the archive, manifest, and the subset's files all exist."""
    needed = [extract_dir(data_dir) / name for name in SUBSET_FILES[subset]]
    return (
        archive_path(data_dir).is_file()
        and manifest_path(data_dir).is_file()
        and all(path.is_file() for path in needed)
    )


def ingest(data_dir: Path, force: bool = False) -> IngestResult:
    """Make the dataset available and verified. Safe to re-run.

    The download is skipped when the archive exists, unless `force` is set. The
    archive's MD5 is always checked against the trusted value before extraction.
    """
    archive = archive_path(data_dir)
    downloaded = False
    if not archive.is_file() or force:
        try:
            download_file(CMAPSS_ARCHIVE.url, archive, expected_md5=CMAPSS_ARCHIVE.md5)
        except ChecksumMismatchError as exc:
            raise IngestionError(str(exc)) from exc
        downloaded = True

    digest = compute_digests(archive)
    if digest.md5 != CMAPSS_ARCHIVE.md5:
        raise IngestionError("local archive does not match the trusted MD5")

    names = extract_archive(archive, extract_dir(data_dir))
    extracted = [extract_dir(data_dir) / name for name in names]
    write_manifest(
        build_manifest(archive, digest, extracted, retrieved_at=utc_now_iso()),
        manifest_path(data_dir),
    )
    return IngestResult(
        downloaded=downloaded,
        archive_sha256=digest.sha256,
        extracted_files=tuple(names),
        manifest_path=manifest_path(data_dir),
    )
