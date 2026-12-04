from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest

from aircraft_pm.data.extract import UnsafeArchiveError, extract_archive


def _make_zip(path: Path, members: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        for name, payload in members.items():
            zf.writestr(name, payload)
    return path


def test_extracts_flat_files(tmp_path: Path) -> None:
    archive = _make_zip(tmp_path / "a.zip", {"train_FD001.txt": b"1 2 3\n"})
    names = extract_archive(archive, tmp_path / "out")
    assert names == ["train_FD001.txt"]
    assert (tmp_path / "out" / "train_FD001.txt").read_bytes() == b"1 2 3\n"


def test_extracts_nested_archive(tmp_path: Path) -> None:
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as zf:
        zf.writestr("RUL_FD001.txt", b"10\n")
    archive = _make_zip(tmp_path / "outer.zip", {"CMAPSSData.zip": inner.getvalue()})
    names = extract_archive(archive, tmp_path / "out")
    assert names == ["RUL_FD001.txt"]
    assert (tmp_path / "out" / "RUL_FD001.txt").exists()


@pytest.mark.parametrize("bad_name", ["../evil.txt", "/etc/passwd", "a/../../b.txt"])
def test_rejects_path_traversal(tmp_path: Path, bad_name: str) -> None:
    archive = _make_zip(tmp_path / "bad.zip", {bad_name: b"x"})
    with pytest.raises(UnsafeArchiveError):
        extract_archive(archive, tmp_path / "out")
    assert not (tmp_path / "evil.txt").exists()
