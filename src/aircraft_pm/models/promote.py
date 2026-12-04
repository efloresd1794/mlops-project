"""Promotion, rollback, and status for the champion alias.

Promotion always runs validation first. A rejected candidate leaves the
champion alias unchanged. Every promotion or rollback is appended to an audit
log and recorded as tags on the model version.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from aircraft_pm.config.settings import Settings
from aircraft_pm.models.gates import QualityGates
from aircraft_pm.models.validate_candidate import (
    ValidationReport,
    current_champion,
    validate,
)

AUDIT_LOG = Path("reports") / "generated" / "promotion_log.jsonl"


@dataclass(frozen=True)
class PromotionOutcome:
    promoted: bool
    candidate_version: str
    previous_champion: str | None
    current_champion: str | None
    report: ValidationReport


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _audit(entry: dict[str, Any], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, sort_keys=True) + "\n")


def _client(settings: Settings) -> MlflowClient:
    return MlflowClient(tracking_uri=settings.mlflow_tracking_uri)


def promote(
    settings: Settings,
    version: str,
    gates: QualityGates,
    log_path: Path = AUDIT_LOG,
) -> PromotionOutcome:
    name = settings.registered_model_name
    alias = settings.champion_alias
    client = _client(settings)
    before = current_champion(client, name, alias)
    previous = str(before.version) if before is not None else None

    report = validate(settings, version, gates)
    if not report.passed:
        client.set_model_version_tag(name, version, "validation_status", "rejected")
        client.set_model_version_tag(
            name, version, "rejection_reasons", "; ".join(report.failure_reasons)[:4000]
        )
        _audit(
            {
                "action": "promotion_rejected",
                "at": _now(),
                "model": name,
                "candidate": version,
                "champion_before": previous,
                "champion_after": previous,
                "failure_reasons": report.failure_reasons,
            },
            log_path,
        )
        return PromotionOutcome(False, version, previous, previous, report)

    client.set_registered_model_alias(name, alias, version)
    client.set_model_version_tag(name, version, "validation_status", "approved")
    client.set_model_version_tag(name, version, "approved_at", _now())
    _audit(
        {
            "action": "promotion_approved",
            "at": _now(),
            "model": name,
            "candidate": version,
            "champion_before": previous,
            "champion_after": version,
            "validation_report": f"reports/generated/validation/{name}-v{version}.json",
        },
        log_path,
    )
    return PromotionOutcome(True, version, previous, version, report)


def rollback(
    settings: Settings, version: str, log_path: Path = AUDIT_LOG
) -> str | None:
    """Point the champion alias at an approved version.

    Returns the previous champion version, or None if there was none.
    """
    name = settings.registered_model_name
    alias = settings.champion_alias
    client = _client(settings)
    try:
        target = client.get_model_version(name, version)
    except MlflowException as exc:
        raise ValueError(f"model version {version} does not exist") from exc
    status = target.tags.get("validation_status")
    if status != "approved":
        raise ValueError(
            f"rollback refused: version {version} has validation_status={status!r}, "
            "not 'approved'"
        )
    before = current_champion(client, name, alias)
    previous = str(before.version) if before is not None else None
    client.set_registered_model_alias(name, alias, version)
    _audit(
        {
            "action": "rollback",
            "at": _now(),
            "model": name,
            "champion_before": previous,
            "champion_after": version,
        },
        log_path,
    )
    return previous


def status(settings: Settings) -> dict[str, Any]:
    name = settings.registered_model_name
    client = _client(settings)
    champion = current_champion(client, name, settings.champion_alias)
    champion_version = str(champion.version) if champion is not None else None
    versions: list[dict[str, Any]] = []
    for mv in client.search_model_versions(f"name='{name}'"):
        version = str(mv.version)
        versions.append(
            {
                "version": version,
                "run_id": mv.run_id,
                "validation_status": mv.tags.get("validation_status", "not validated"),
                "is_champion": version == champion_version,
            }
        )
    return {
        "model": name,
        "alias": settings.champion_alias,
        "champion_version": champion_version,
        "champion_run_id": champion.run_id if champion is not None else None,
        "versions": sorted(versions, key=lambda v: int(v["version"])),
    }
