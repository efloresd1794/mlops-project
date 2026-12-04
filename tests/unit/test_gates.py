from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from aircraft_pm.models.gates import (
    CandidateEvidence,
    ChampionEvidence,
    QualityGates,
    evaluate_gates,
    load_gates,
)

PROTOCOL = "fd001-engine-holdout-v1"
GATES = QualityGates.model_validate(
    {
        "absolute": {"max_validation_mae_cycles": 25.0, "min_validation_r2": 0.5},
        "relative_to_naive_baseline": {"min_relative_mae_improvement": 0.25},
        "champion_comparison": {"max_mae_regression_cycles": 1.0},
    }
)


def _evidence(**overrides: object) -> CandidateEvidence:
    base: dict[str, object] = {
        "validation_mae_cycles": 20.0,
        "validation_r2": 0.77,
        "protocol_version": PROTOCOL,
        "dataset_sha256": "abc",
        "preprocessing_sha256": "def",
        "split_sha256": "split-a",
        "signature_present": True,
        "smoke_prediction_ok": True,
        "naive_validation_mae_cycles": 50.0,
        "expected_protocol_version": PROTOCOL,
        "champion": None,
    }
    base.update(overrides)
    return CandidateEvidence(**base)  # type: ignore[arg-type]


def _failed(decision: object) -> set[str]:
    return {c.name for c in decision.checks if not c.passed}  # type: ignore[attr-defined]


def test_good_first_candidate_passes_all_gates() -> None:
    decision = evaluate_gates(_evidence(), GATES)
    assert decision.passed, decision.failure_reasons


def test_naive_baseline_fails_absolute_and_relative_gates() -> None:
    decision = evaluate_gates(
        _evidence(validation_mae_cycles=50.8, validation_r2=-0.01), GATES
    )
    assert not decision.passed
    assert {"absolute_mae", "absolute_r2", "beats_naive_baseline"} <= _failed(decision)


def test_missing_metric_fails_without_crashing() -> None:
    decision = evaluate_gates(_evidence(validation_mae_cycles=None), GATES)
    assert "required_metrics_finite" in _failed(decision)
    assert "absolute_mae" in _failed(decision)


def test_non_finite_metric_fails() -> None:
    decision = evaluate_gates(_evidence(validation_mae_cycles=float("nan")), GATES)
    assert "required_metrics_finite" in _failed(decision)


def test_missing_signature_or_failed_smoke_fails() -> None:
    decision = evaluate_gates(
        _evidence(signature_present=False, smoke_prediction_ok=False), GATES
    )
    assert {"signature_present", "smoke_prediction"} <= _failed(decision)


def test_protocol_mismatch_fails() -> None:
    decision = evaluate_gates(_evidence(protocol_version="other"), GATES)
    assert "protocol_recorded" in _failed(decision)


def test_candidate_not_materially_worse_than_champion_passes() -> None:
    champion = ChampionEvidence("1", 20.0, PROTOCOL, "abc", "split-a")
    decision = evaluate_gates(
        _evidence(validation_mae_cycles=20.9, champion=champion), GATES
    )
    assert decision.passed, decision.failure_reasons


def test_candidate_worse_than_champion_is_rejected() -> None:
    champion = ChampionEvidence("1", 18.0, PROTOCOL, "abc", "split-a")
    decision = evaluate_gates(
        _evidence(validation_mae_cycles=20.0, champion=champion), GATES
    )
    assert "not_materially_worse_than_champion" in _failed(decision)


def test_champion_on_different_dataset_is_not_comparable() -> None:
    champion = ChampionEvidence("1", 20.0, PROTOCOL, "different-hash", "split-a")
    decision = evaluate_gates(_evidence(champion=champion), GATES)
    assert "champion_comparable" in _failed(decision)
    assert "not_materially_worse_than_champion" in _failed(decision)


def test_champion_on_different_validation_split_is_not_comparable() -> None:
    """Same dataset, different engines held out: MAEs are not comparable."""
    champion = ChampionEvidence("1", 20.0, PROTOCOL, "abc", "split-other")
    decision = evaluate_gates(_evidence(champion=champion), GATES)
    assert "champion_comparable" in _failed(decision)
    assert "not_materially_worse_than_champion" in _failed(decision)


def test_champion_without_split_hash_is_not_comparable() -> None:
    champion = ChampionEvidence("1", 20.0, PROTOCOL, "abc", None)
    decision = evaluate_gates(_evidence(champion=champion), GATES)
    assert "champion_comparable" in _failed(decision)


def test_every_failure_is_reported_not_just_the_first() -> None:
    decision = evaluate_gates(
        _evidence(
            validation_mae_cycles=60.0, validation_r2=0.1, signature_present=False
        ),
        GATES,
    )
    assert len(decision.failure_reasons) >= 3


def test_load_gates_from_repository_config() -> None:
    path = Path(__file__).resolve().parents[2] / "configs" / "quality_gates.yaml"
    gates = load_gates(path)
    assert gates.absolute.max_validation_mae_cycles == 25.0


def test_invalid_thresholds_are_rejected() -> None:
    with pytest.raises(ValidationError):
        QualityGates.model_validate(
            {
                "absolute": {"max_validation_mae_cycles": -1, "min_validation_r2": 0.5},
                "relative_to_naive_baseline": {"min_relative_mae_improvement": 0.25},
                "champion_comparison": {"max_mae_regression_cycles": 1.0},
            }
        )
