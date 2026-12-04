"""End-to-end check on real FD001 data, skipped when data is not downloaded."""

from __future__ import annotations

from pathlib import Path

import pytest

from aircraft_pm.models.experiment import prepare

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


@pytest.mark.skipif(
    not (DATA_DIR / "raw" / "cmapss" / "RUL_FD001.txt").exists(),
    reason="C-MAPSS not downloaded; run `make data-download`",
)
def test_no_engine_leakage_and_test_shape_on_real_data() -> None:
    prepared = prepare(DATA_DIR, seed=42)
    train_ids = set(prepared.split.train_engines)
    val_ids = set(prepared.split.validation_engines)
    assert train_ids.isdisjoint(val_ids)
    assert len(train_ids) + len(val_ids) == 100
    assert prepared.test_features_last.shape[0] == 100
    assert prepared.test_target_last.shape[0] == 100
    assert prepared.train_features.shape[0] == prepared.train_target.shape[0]
    assert prepared.validation_features.shape[0] == prepared.validation_target.shape[0]
