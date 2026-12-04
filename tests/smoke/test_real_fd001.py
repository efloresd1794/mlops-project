"""Smoke test against the real NASA C-MAPSS files, if they have been downloaded.

Skipped automatically when `make data-download` has not been run, so CI and
clean checkouts still pass. The raw data is never committed.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from aircraft_pm.data.validation import validate_subset

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "cmapss"


@pytest.mark.skipif(
    not (RAW_DIR / "train_FD001.txt").exists(),
    reason="C-MAPSS not downloaded; run `make data-download`",
)
def test_real_fd001_passes_validation() -> None:
    report = validate_subset(RAW_DIR, "FD001")
    assert report.passed, report.failures
