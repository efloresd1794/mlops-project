"""Dataset provenance manifest: source, retrieval time, sizes, and checksums."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from aircraft_pm.common.fileio import atomic_write_text
from aircraft_pm.data.download import FileDigest, compute_digests
from aircraft_pm.data.sources import CITATION, CMAPSS_ARCHIVE, ZENODO_RECORD_URL


@dataclass
class ManifestFile:
    name: str
    size_bytes: int
    sha256: str


@dataclass
class DatasetManifest:
    dataset: str
    citation: str
    simulated_data_notice: str
    source_record: str
    source_url: str
    trusted_md5: str
    retrieved_at: str
    archive: dict[str, object]
    files: list[ManifestFile] = field(default_factory=list)


def build_manifest(
    archive_path: Path,
    digest: FileDigest,
    extracted_files: list[Path],
    retrieved_at: str,
) -> DatasetManifest:
    files = []
    for path in sorted(extracted_files):
        file_digest = compute_digests(path)
        files.append(
            ManifestFile(
                name=path.name,
                size_bytes=file_digest.size_bytes,
                sha256=file_digest.sha256,
            )
        )
    return DatasetManifest(
        dataset="NASA C-MAPSS Turbofan Engine Degradation Simulation",
        citation=CITATION,
        simulated_data_notice=(
            "Simulated turbofan degradation data (C-MAPSS). Not telemetry from real "
            "aircraft. Not for operational or airworthiness decisions."
        ),
        source_record=ZENODO_RECORD_URL,
        source_url=CMAPSS_ARCHIVE.url,
        trusted_md5=CMAPSS_ARCHIVE.md5,
        retrieved_at=retrieved_at,
        archive={
            "name": archive_path.name,
            "size_bytes": digest.size_bytes,
            "md5": digest.md5,
            "sha256": digest.sha256,
        },
        files=files,
    )


def write_manifest(manifest: DatasetManifest, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(manifest)
    atomic_write_text(path, json.dumps(payload, indent=2) + "\n")
