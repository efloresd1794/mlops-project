from __future__ import annotations

from pathlib import Path

import pytest

from aircraft_pm.data.validation import validate_subset

N = 26


def _row(engine: int, cycle: int) -> str:
    values = [engine, cycle] + [0.5] * (N - 2)
    return " ".join(str(v) for v in values)


def _write_subset(
    root: Path,
    *,
    train_rows: list[str] | None = None,
    test_rows: list[str] | None = None,
    rul: str = "7\n",
    subset: str = "FD001",
) -> None:
    default_train = [_row(1, c) for c in (1, 2, 3)] + [_row(2, c) for c in (1, 2)]
    train_rows = train_rows or default_train
    test_rows = test_rows or [_row(1, c) for c in (1, 2)]
    (root / f"train_{subset}.txt").write_text("\n".join(train_rows) + "\n")
    (root / f"test_{subset}.txt").write_text("\n".join(test_rows) + "\n")
    (root / f"RUL_{subset}.txt").write_text(rul)


def test_valid_subset_passes(tmp_path: Path) -> None:
    _write_subset(tmp_path)
    report = validate_subset(tmp_path, "FD001")
    assert report.passed, report.failures


def test_missing_file_fails(tmp_path: Path) -> None:
    _write_subset(tmp_path)
    (tmp_path / "RUL_FD001.txt").unlink()
    report = validate_subset(tmp_path, "FD001")
    assert not report.passed
    assert any("RUL_FD001.txt" in f for f in report.failures)


def test_duplicate_keys_fail(tmp_path: Path) -> None:
    _write_subset(tmp_path, train_rows=[_row(1, 1), _row(1, 1)])
    report = validate_subset(tmp_path, "FD001")
    assert not report.passed
    assert any("duplicate" in f for f in report.failures)


def test_non_contiguous_cycles_fail(tmp_path: Path) -> None:
    _write_subset(tmp_path, train_rows=[_row(1, 1), _row(1, 3)])
    report = validate_subset(tmp_path, "FD001")
    assert any("not contiguous" in f for f in report.failures)


def test_wrong_column_count_fails(tmp_path: Path) -> None:
    _write_subset(tmp_path, train_rows=["1 1 0.5"])
    report = validate_subset(tmp_path, "FD001")
    assert any("expected 26 columns" in f for f in report.failures)


def test_rul_count_must_match_test_engines(tmp_path: Path) -> None:
    _write_subset(tmp_path, rul="7\n8\n")
    report = validate_subset(tmp_path, "FD001")
    assert any("RUL label count" in f for f in report.failures)


@pytest.mark.parametrize("subset", ["FD999"])
def test_unknown_subset_fails(tmp_path: Path, subset: str) -> None:
    assert not validate_subset(tmp_path, subset).passed
