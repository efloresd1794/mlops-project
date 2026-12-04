"""Schema, inventory, and integrity checks for C-MAPSS text files."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from aircraft_pm.data.sources import N_COLUMNS, SUBSET_FILES

COLUMN_NAMES: tuple[str, ...] = (
    "engine_id",
    "cycle",
    "setting_1",
    "setting_2",
    "setting_3",
    *(f"sensor_{i}" for i in range(1, 22)),
)


@dataclass
class ValidationReport:
    subset: str
    passed: bool = True
    failures: list[str] = field(default_factory=list)

    def fail(self, message: str) -> None:
        self.passed = False
        self.failures.append(message)


def read_cmapss_text(path: Path) -> pd.DataFrame:
    """Read a whitespace-separated C-MAPSS file into a typed DataFrame."""
    frame = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    frame = frame.dropna(axis=1, how="all")  # some releases have trailing spaces
    if frame.shape[1] == N_COLUMNS:
        frame.columns = list(COLUMN_NAMES)
    return frame


def validate_subset(data_dir: Path, subset: str) -> ValidationReport:
    """Validate file presence, column schema, nulls, keys, and RUL label shape."""
    report = ValidationReport(subset=subset)
    if subset not in SUBSET_FILES:
        report.fail(f"Unknown subset {subset!r}")
        return report

    expected = SUBSET_FILES[subset]
    for name in expected:
        if not (data_dir / name).is_file():
            report.fail(f"Missing expected file: {name}")
    if not report.passed:
        return report

    train = read_cmapss_text(data_dir / f"train_{subset}.txt")
    test = read_cmapss_text(data_dir / f"test_{subset}.txt")
    rul = pd.read_csv(data_dir / f"RUL_{subset}.txt", header=None)

    for label, frame in (("train", train), ("test", test)):
        if frame.shape[1] != N_COLUMNS:
            report.fail(
                f"{label}: expected {N_COLUMNS} columns, found {frame.shape[1]}"
            )
            continue
        if list(frame.columns) != list(COLUMN_NAMES):
            report.fail(f"{label}: unexpected column names")
        if frame.isna().any().any():
            report.fail(f"{label}: contains null values")
        if not frame.map(lambda x: isinstance(x, (int, float))).all().all():
            report.fail(f"{label}: non-numeric values present")
        dup = frame.duplicated(subset=["engine_id", "cycle"]).sum()
        if dup:
            report.fail(f"{label}: {dup} duplicate (engine_id, cycle) keys")
        ordered = frame.sort_values(["engine_id", "cycle"]).index.equals(frame.index)
        if not ordered:
            report.fail(f"{label}: rows are not ordered by engine_id, cycle")
        cycles_per_engine = frame.groupby("engine_id")["cycle"]
        if (cycles_per_engine.diff().dropna() != 1).any():
            report.fail(f"{label}: cycles are not contiguous per engine")

    if not report.passed and ("engine_id" not in train or "engine_id" not in test):
        return report  # schema already failed; cross-file checks would be meaningless
    if rul.shape[0] != test["engine_id"].nunique():
        report.fail(
            f"RUL label count {rul.shape[0]} != test engine count "
            f"{test['engine_id'].nunique()}"
        )
    if rul.shape[1] != 1:
        report.fail(f"RUL file should have 1 column, found {rul.shape[1]}")
    if (rul.iloc[:, 0] < 0).any():
        report.fail("RUL labels contain negative values")
    return report
