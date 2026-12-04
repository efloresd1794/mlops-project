from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aircraft_pm.pipeline.batch import (
    METADATA_NAME,
    PREDICTIONS_NAME,
    input_fingerprint,
    score_in_batches,
    write_predictions,
)
from aircraft_pm.pipeline.ingestion import is_present
from aircraft_pm.pipeline.monitoring import (
    MonitoringReport,
    PredictionReference,
    Thresholds,
    evaluate,
    load_prediction_reference,
    resolve_prediction_reference,
    save_prediction_reference,
)


class _Const:
    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return np.full(len(frame), 10.0)


def test_score_in_batches_matches_single_call() -> None:
    frame = pd.DataFrame({"a": np.arange(7, dtype=float)})
    out = score_in_batches(_Const(), frame, batch_size=3)
    assert out.shape == (7,)
    assert np.all(out == 10.0)


def test_score_in_batches_rejects_bad_batch_size() -> None:
    with pytest.raises(ValueError):
        score_in_batches(_Const(), pd.DataFrame({"a": [1.0]}), batch_size=0)


def _meta(fingerprint: str) -> dict[str, object]:
    return {
        "input_fingerprint": fingerprint,
        "model_version": "3",
        "batch_run_id": "r1",
    }


def test_write_predictions_is_idempotent(tmp_path: Path) -> None:
    out = tmp_path / "2026-01-01" / "r1"
    preds = pd.DataFrame({"engine_id": [1, 2], "predicted_rul_cycles": [5.0, 6.0]})
    assert write_predictions(out, preds, _meta("fp")) is True
    assert write_predictions(out, preds, _meta("fp")) is False  # same input: no rewrite
    assert sorted(p.name for p in out.iterdir()) == sorted(
        [PREDICTIONS_NAME, METADATA_NAME]
    )


def test_write_predictions_overwrites_when_input_changes(tmp_path: Path) -> None:
    out = tmp_path / "d" / "r1"
    write_predictions(out, pd.DataFrame({"engine_id": [1]}), _meta("fp1"))
    assert (
        write_predictions(out, pd.DataFrame({"engine_id": [9]}), _meta("fp2")) is True
    )
    csv = pd.read_csv(out / PREDICTIONS_NAME)
    assert csv["engine_id"].tolist() == [9]
    assert json.loads((out / METADATA_NAME).read_text())["status"] == "complete"


def test_incomplete_batch_is_rewritten_not_skipped(tmp_path: Path) -> None:
    out = tmp_path / "d" / "r1"
    out.mkdir(parents=True)
    (out / PREDICTIONS_NAME).write_text("partial")  # no metadata: a crashed run
    preds = pd.DataFrame({"engine_id": [1]})
    assert write_predictions(out, preds, _meta("fp")) is True
    assert pd.read_csv(out / PREDICTIONS_NAME)["engine_id"].tolist() == [1]


def test_input_fingerprint_is_stable_and_sensitive() -> None:
    a = pd.DataFrame({"x": [1.0, 2.0]})
    assert input_fingerprint(a) == input_fingerprint(a.copy())
    assert input_fingerprint(a) != input_fingerprint(pd.DataFrame({"x": [1.0, 2.5]}))


THRESHOLDS = Thresholds(
    max_feature_z_shift=3.0,
    max_prediction_mean_shift_cycles=20.0,
    max_missing_fraction=0.0,
)
REFERENCE = {"feature_mean": {"x": 0.0}, "feature_std": {"x": 1.0}}


def _reference(mean: float, version: str = "6") -> PredictionReference:
    return PredictionReference(
        model_version=version,
        batch_run_id="ref-batch",
        mean_rul_cycles=mean,
        std_rul_cycles=10.0,
        rows=2,
        established_at_utc="2026-01-01T00:00:00+00:00",
    )


def _evaluate(**overrides: object) -> MonitoringReport:
    kwargs: dict[str, object] = {
        "batch_run_id": "r",
        "model_version": "6",
        "inputs": pd.DataFrame({"x": [0.1, -0.1, 0.0]}),
        "predictions": np.array([50.0, 52.0]),
        "reference": REFERENCE,
        "prediction_reference": _reference(51.0),
        "thresholds": THRESHOLDS,
        "sources": {},
    }
    kwargs.update(overrides)
    return evaluate(**kwargs)  # type: ignore[arg-type]


def test_monitoring_no_alerts_for_matching_batch() -> None:
    assert _evaluate().alerts == []


def test_monitoring_flags_input_drift_prediction_drift_and_missing_values() -> None:
    report = _evaluate(
        inputs=pd.DataFrame({"x": [5.0, np.nan, 5.0]}),
        predictions=np.array([100.0, 100.0]),
        prediction_reference=_reference(50.0),
    )
    text = " | ".join(report.alerts)
    assert "data quality" in text
    assert "input drift" in text
    assert "prediction drift" in text


def test_first_batch_establishes_reference_without_prediction_alert() -> None:
    report = _evaluate(predictions=np.array([100.0, 100.0]), prediction_reference=None)
    assert all("prediction drift" not in a for a in report.alerts)
    assert any("reference established" in n for n in report.notes)


def test_champion_change_does_not_compare_predictions() -> None:
    report = _evaluate(
        predictions=np.array([200.0, 200.0]),
        prediction_reference=_reference(50.0, version="5"),
        model_version="6",
    )
    assert all("prediction drift" not in a for a in report.alerts)
    assert any("champion changed" in n for n in report.notes)


def test_prediction_reference_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "prediction_reference.json"
    save_prediction_reference(path, _reference(42.0))
    loaded = load_prediction_reference(path)
    assert loaded is not None
    assert loaded.mean_rul_cycles == 42.0
    assert load_prediction_reference(tmp_path / "missing.json") is None


def test_is_present_requires_all_files(tmp_path: Path) -> None:
    assert is_present(tmp_path) is False
    (tmp_path / "raw" / "cmapss").mkdir(parents=True)
    (tmp_path / "manifests").mkdir()
    (tmp_path / "raw" / "CMAPSSData.zip").write_bytes(b"x")
    (tmp_path / "manifests" / "cmapss_manifest.json").write_text("{}")
    assert is_present(tmp_path) is False  # subset files still missing
    for name in ("train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt"):
        (tmp_path / "raw" / "cmapss" / name).write_text("1")
    assert is_present(tmp_path) is True


def test_resolve_reference_keeps_same_version_reference() -> None:
    existing = _reference(50.0, version="6")
    ref, reset = resolve_prediction_reference(
        existing, np.array([1.0]), "6", "new-batch"
    )
    assert ref is existing and reset is False


def test_resolve_reference_resets_when_champion_changes() -> None:
    ref, reset = resolve_prediction_reference(
        _reference(50.0, version="6"), np.array([90.0, 92.0]), "8", "batch-8"
    )
    assert reset is True
    assert ref.model_version == "8"
    assert ref.batch_run_id == "batch-8"
    assert ref.mean_rul_cycles == 91.0


def test_resolve_reference_creates_first_reference() -> None:
    ref, reset = resolve_prediction_reference(None, np.array([10.0]), "6", "b1")
    assert reset is True and ref.model_version == "6"
