"""Shared settings for the aircraft-pm DAGs. Keep this module import-light."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

DEFAULT_ARGS: dict[str, Any] = {
    "owner": "aircraft-pm",
    "retries": 2,
    "retry_delay": timedelta(seconds=30),
    "execution_timeout": timedelta(minutes=30),
}
START_DATE_DEFAULT = "2026-01-01"
GATES_PATH = "/opt/aircraft-pm/configs/quality_gates.yaml"


def safe_id(value: str) -> str:
    """Turn an Airflow run ID into a safe directory name."""
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in value)
