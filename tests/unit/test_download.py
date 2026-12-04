from __future__ import annotations

import hashlib
import io
import urllib.request
from pathlib import Path

import pytest

from aircraft_pm.data import download as dl


class _FakeResponse(io.BytesIO):
    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def test_compute_digests_matches_hashlib(tmp_path: Path) -> None:
    payload = b"turbofan" * 1000
    path = tmp_path / "f.bin"
    path.write_bytes(payload)
    digest = dl.compute_digests(path)
    assert digest.size_bytes == len(payload)
    assert digest.md5 == hashlib.md5(payload, usedforsecurity=False).hexdigest()
    assert digest.sha256 == hashlib.sha256(payload).hexdigest()


def test_download_accepts_matching_md5(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"archive-bytes"
    expected = hashlib.md5(payload, usedforsecurity=False).hexdigest()
    monkeypatch.setattr(
        urllib.request, "urlopen", lambda *a, **k: _FakeResponse(payload)
    )
    dest = tmp_path / "raw" / "archive.zip"
    digest = dl.download_file("https://example.invalid/x", dest, expected_md5=expected)
    assert dest.read_bytes() == payload
    assert digest.md5 == expected
    assert not dest.with_name("archive.zip.part").exists()


def test_download_rejects_bad_md5_and_keeps_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        urllib.request, "urlopen", lambda *a, **k: _FakeResponse(b"tampered")
    )
    dest = tmp_path / "archive.zip"
    with pytest.raises(dl.ChecksumMismatchError):
        dl.download_file("https://example.invalid/x", dest, expected_md5="0" * 32)
    assert not dest.exists()
    assert not dest.with_name("archive.zip.part").exists()
