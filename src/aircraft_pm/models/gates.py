"""Quality gates: configuration and pure decision logic (no MLflow calls here)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class AbsoluteGates(BaseModel):
    max_validation_mae_cycles: float = Field(gt=0)
    min_validation_r2: float = Field(le=1.0)


class RelativeToNaiveGates(BaseModel):
    min_relative_mae_improvement: float = Field(ge=0.0, lt=1.0)


class ChampionGates(BaseModel):
    max_mae_regression_cycles: float = Field(ge=0.0)


class QualityGates(BaseModel):
    absolute: AbsoluteGates
    relative_to_naive_baseline: RelativeToNaiveGates
    champion_comparison: ChampionGates

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump()


def load_gates(path: Path) -> QualityGates:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return QualityGates.model_validate(raw)


@dataclass(frozen=True)
class ChampionEvidence:
    version: str
    validation_mae_cycles: float
    protocol_version: str | None
    dataset_sha256: str | None
    split_sha256: str | None = None


@dataclass(frozen=True)
class CandidateEvidence:
    validation_mae_cycles: float | None
    validation_r2: float | None
    protocol_version: str | None
    dataset_sha256: str | None
    preprocessing_sha256: str | None
    split_sha256: str | None
    signature_present: bool
    smoke_prediction_ok: bool
    naive_validation_mae_cycles: float
    expected_protocol_version: str
    champion: ChampionEvidence | None = None


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str


@dataclass
class GateDecision:
    checks: list[Check] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)

    @property
    def failure_reasons(self) -> list[str]:
        return [f"{c.name}: {c.detail}" for c in self.checks if not c.passed]


def _finite(value: float | None) -> bool:
    return value is not None and math.isfinite(value)


def evaluate_gates(evidence: CandidateEvidence, gates: QualityGates) -> GateDecision:
    """Apply every gate. All checks are reported, not just the first failure."""
    decision = GateDecision()
    add = decision.checks.append

    metrics_ok = _finite(evidence.validation_mae_cycles) and _finite(
        evidence.validation_r2
    )
    add(
        Check(
            "required_metrics_finite",
            metrics_ok,
            "validation MAE and R² are present and finite"
            if metrics_ok
            else "validation MAE or R² is missing or non-finite",
        )
    )
    add(
        Check(
            "protocol_recorded",
            evidence.protocol_version == evidence.expected_protocol_version,
            f"candidate protocol={evidence.protocol_version!r}, "
            f"expected={evidence.expected_protocol_version!r}",
        )
    )
    add(
        Check(
            "dataset_and_preprocessing_recorded",
            bool(evidence.dataset_sha256) and bool(evidence.preprocessing_sha256),
            "dataset and preprocessing hashes are recorded"
            if evidence.dataset_sha256 and evidence.preprocessing_sha256
            else "missing dataset or preprocessing hash",
        )
    )
    add(
        Check(
            "signature_present",
            evidence.signature_present,
            "model signature is logged"
            if evidence.signature_present
            else "model has no signature",
        )
    )
    add(
        Check(
            "smoke_prediction",
            evidence.smoke_prediction_ok,
            "registered model loads and predicts finite values"
            if evidence.smoke_prediction_ok
            else "registered model failed to load or predict",
        )
    )

    mae = evidence.validation_mae_cycles
    mae_limit = gates.absolute.max_validation_mae_cycles
    add(
        Check(
            "absolute_mae",
            _finite(mae) and mae <= mae_limit,  # type: ignore[operator]
            f"validation MAE {mae} <= {mae_limit}",
        )
    )
    r2 = evidence.validation_r2
    r2_floor = gates.absolute.min_validation_r2
    add(
        Check(
            "absolute_r2",
            _finite(r2) and r2 >= r2_floor,  # type: ignore[operator]
            f"validation R² {r2} >= {r2_floor}",
        )
    )

    naive_mae = evidence.naive_validation_mae_cycles
    required_mae = naive_mae * (
        1.0 - gates.relative_to_naive_baseline.min_relative_mae_improvement
    )
    add(
        Check(
            "beats_naive_baseline",
            _finite(mae) and mae <= required_mae,  # type: ignore[operator]
            f"validation MAE {mae} <= {required_mae:.4f} "
            f"(naive {naive_mae:.4f} minus the required relative improvement)",
        )
    )

    champion = evidence.champion
    if champion is not None:
        comparable = (
            champion.protocol_version == evidence.expected_protocol_version
            and champion.dataset_sha256 == evidence.dataset_sha256
            and champion.split_sha256 is not None
            and champion.split_sha256 == evidence.split_sha256
        )
        add(
            Check(
                "champion_comparable",
                comparable,
                f"champion {champion.version} uses the same protocol, dataset, "
                "and validation split"
                if comparable
                else (
                    f"champion {champion.version} was evaluated on a different "
                    "protocol, dataset, or validation split"
                ),
            )
        )
        limit = (
            champion.validation_mae_cycles
            + gates.champion_comparison.max_mae_regression_cycles
        )
        add(
            Check(
                "not_materially_worse_than_champion",
                comparable and _finite(mae) and mae <= limit,  # type: ignore[operator]
                f"validation MAE {mae} <= champion {champion.validation_mae_cycles} "
                f"+ {gates.champion_comparison.max_mae_regression_cycles}",
            )
        )
    return decision
