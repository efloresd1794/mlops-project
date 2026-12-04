"""Provenance constants for the NASA C-MAPSS dataset.

The checksum below is the MD5 published by Zenodo for record 15346912
(file CMAPSSData.zip). It is a trusted, externally published value, so the
downloader verifies it. Other values are recorded locally after download.
"""

from __future__ import annotations

from dataclasses import dataclass

ZENODO_RECORD_URL = "https://zenodo.org/records/15346912"
NASA_PCOE_PAGE_URL = (
    "https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/"
    "pcoe/pcoe-data-set-repository/"
)
CITATION = (
    'A. Saxena and K. Goebel (2008). "Turbofan Engine Degradation Simulation '
    'Data Set", NASA Prognostics Data Repository, NASA Ames Research Center, '
    "Moffett Field, CA."
)


@dataclass(frozen=True)
class RemoteArchive:
    """A downloadable archive with its trusted checksum."""

    name: str
    url: str
    md5: str
    size_bytes: int


CMAPSS_ARCHIVE = RemoteArchive(
    name="CMAPSSData.zip",
    url="https://zenodo.org/api/records/15346912/files/CMAPSSData.zip/content",
    md5="79a22f36e80606c69d0e9e4da5bb2b7a",
    size_bytes=12_425_978,
)

# Files that must be present in CMAPSSData.zip for a given subset.
SUBSET_FILES: dict[str, tuple[str, ...]] = {
    subset: (f"train_{subset}.txt", f"test_{subset}.txt", f"RUL_{subset}.txt")
    for subset in ("FD001", "FD002", "FD003", "FD004")
}

# C-MAPSS text files: unit, cycle, 3 operating settings, 21 sensors.
N_COLUMNS = 26
