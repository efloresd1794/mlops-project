"""Validation and promotion task: run gates on each candidate and promote passes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from aircraft_pm.config.settings import Settings
from aircraft_pm.models.gates import load_gates
from aircraft_pm.models.promote import promote


def validate_and_promote(
    settings: Settings, versions: list[str], gates_path: Path
) -> list[dict[str, Any]]:
    """Promote each candidate that passes. Rejections leave the champion unchanged."""
    gates = load_gates(gates_path)
    log_path = Path(settings.reports_dir) / "generated" / "promotion_log.jsonl"
    outcomes: list[dict[str, Any]] = []
    for version in versions:
        result = promote(settings, version, gates, log_path=log_path)
        outcomes.append(
            {
                "candidate_version": version,
                "promoted": result.promoted,
                "champion_before": result.previous_champion,
                "champion_after": result.current_champion,
                "failure_reasons": result.report.failure_reasons,
            }
        )
    return outcomes
