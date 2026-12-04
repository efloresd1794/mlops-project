"""Validate a registered candidate against the quality gates.

Reads MLflow for the candidate and champion evidence, computes the naive
baseline on the same protocol, runs a smoke prediction from the registry, and
writes a machine-readable report. It never changes an alias.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.models import get_model_info
from sklearn.dummy import DummyRegressor

from aircraft_pm import __version__
from aircraft_pm.common.fileio import atomic_write_text
from aircraft_pm.config.settings import Settings
from aircraft_pm.models.experiment import PROTOCOL_VERSION, feature_frame, prepare
from aircraft_pm.models.gates import (
    CandidateEvidence,
    ChampionEvidence,
    QualityGates,
    evaluate_gates,
)

SMOKE_ROWS = 50


@dataclass
class ValidationReport:
    model_name: str
    candidate_version: str
    candidate_run_id: str
    champion_version: str | None
    protocol_version: str
    dataset_sha256: str
    preprocessing_sha256: str | None
    split_sha256: str | None
    metrics: dict[str, float | None]
    thresholds: dict[str, Any]
    checks: list[dict[str, Any]] = field(default_factory=list)
    passed: bool = False
    failure_reasons: list[str] = field(default_factory=list)
    timestamp_utc: str = ""
    code_revision: str = f"aircraft-pm {__version__}; unversioned (no git repository)"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def current_champion(client: MlflowClient, model_name: str, alias: str) -> Any | None:
    """Return the version behind `alias`, or None if the model or alias is absent.

    Reads the model's alias map first, so a missing alias is not confused with a
    server error. Any other failure (server down, auth) is raised.
    """
    try:
        registered = client.get_registered_model(model_name)
    except MlflowException as exc:
        if exc.error_code == "RESOURCE_DOES_NOT_EXIST":
            return None
        raise
    if alias not in (registered.aliases or {}):
        return None
    return client.get_model_version_by_alias(model_name, alias)


def _champion_evidence(
    client: MlflowClient, model_name: str, alias: str
) -> ChampionEvidence | None:
    version = current_champion(client, model_name, alias)
    if version is None:
        return None
    run = client.get_run(version.run_id)
    mae = run.data.metrics.get("val_mae_cycles")
    return ChampionEvidence(
        version=str(version.version),
        validation_mae_cycles=float(mae) if mae is not None else math.nan,
        protocol_version=run.data.tags.get("validation_protocol"),
        dataset_sha256=run.data.tags.get("dataset_sha256"),
        split_sha256=run.data.tags.get("split_sha256"),
    )


def validate(
    settings: Settings,
    version: str,
    gates: QualityGates,
    report_dir: Path | None = None,
) -> ValidationReport:
    name = settings.registered_model_name
    data_dir = Path(settings.data_dir).resolve()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)

    mv = client.get_model_version(name, version)
    if not mv.run_id:
        raise ValueError(f"model version {version} has no source run")
    run_id: str = mv.run_id
    run = client.get_run(run_id)
    tags = run.data.tags
    metrics = run.data.metrics
    champion = _champion_evidence(client, name, settings.champion_alias)
    if champion is not None and str(champion.version) == str(version):
        champion = None  # re-validating the current champion compares it with itself

    prepared = prepare(data_dir, seed=int(run.data.params["seed"]))
    naive = DummyRegressor(strategy="median").fit(
        feature_frame(prepared.train_features, prepared.artifact),
        prepared.train_target,
    )
    naive_mae = float(
        np.mean(
            np.abs(
                prepared.validation_target
                - naive.predict(
                    feature_frame(prepared.validation_features, prepared.artifact)
                )
            )
        )
    )

    signature_present = True
    try:
        info = get_model_info(f"models:/{name}/{version}")
        signature_present = info.signature is not None
    except MlflowException:
        signature_present = False

    smoke_ok = False
    try:
        loaded = mlflow.sklearn.load_model(f"models:/{name}/{version}")
        sample = feature_frame(prepared.validation_features, prepared.artifact).head(
            SMOKE_ROWS
        )
        preds = np.asarray(loaded.predict(sample))
        smoke_ok = preds.shape == (len(sample),) and bool(np.isfinite(preds).all())
    except Exception:
        smoke_ok = False

    evidence = CandidateEvidence(
        validation_mae_cycles=metrics.get("val_mae_cycles"),
        validation_r2=metrics.get("val_r2"),
        protocol_version=tags.get("validation_protocol"),
        dataset_sha256=tags.get("dataset_sha256"),
        preprocessing_sha256=tags.get("preprocessing_sha256"),
        split_sha256=tags.get("split_sha256"),
        signature_present=signature_present,
        smoke_prediction_ok=smoke_ok,
        naive_validation_mae_cycles=naive_mae,
        expected_protocol_version=PROTOCOL_VERSION,
        champion=champion,
    )
    decision = evaluate_gates(evidence, gates)

    report = ValidationReport(
        model_name=name,
        candidate_version=str(version),
        candidate_run_id=run_id,
        champion_version=champion.version if champion else None,
        protocol_version=PROTOCOL_VERSION,
        dataset_sha256=tags.get("dataset_sha256", ""),
        preprocessing_sha256=tags.get("preprocessing_sha256"),
        split_sha256=tags.get("split_sha256"),
        metrics={
            "val_mae_cycles": metrics.get("val_mae_cycles"),
            "val_rmse_cycles": metrics.get("val_rmse_cycles"),
            "val_r2": metrics.get("val_r2"),
            "naive_val_mae_cycles": naive_mae,
            "champion_val_mae_cycles": champion.validation_mae_cycles
            if champion
            else None,
        },
        thresholds=gates.as_dict(),
        checks=[asdict(c) for c in decision.checks],
        passed=decision.passed,
        failure_reasons=decision.failure_reasons,
        timestamp_utc=datetime.now(UTC).isoformat(timespec="seconds"),
    )

    report_dir = report_dir or Path(settings.reports_dir) / "generated" / "validation"
    report_dir.mkdir(parents=True, exist_ok=True)
    path = report_dir / f"{name}-v{version}.json"
    atomic_write_text(path, json.dumps(report.to_dict(), indent=2) + "\n")
    client.log_dict(run_id, report.to_dict(), "validation_report.json")
    client.set_model_version_tag(
        name, str(version), "last_validation_passed", str(report.passed).lower()
    )
    return report
