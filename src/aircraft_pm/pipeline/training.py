"""Training task: resolve the processed dataset, train candidates, register them."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from aircraft_pm.config.settings import Settings
from aircraft_pm.models.tracking import dataset_sha256, train_and_register
from aircraft_pm.pipeline.preprocessing import load_dataset_version


class StaleDatasetError(RuntimeError):
    """Raised when the processed data does not match the current raw archive."""


@dataclass(frozen=True)
class TrainingOutcome:
    dataset_version: str
    candidates: dict[str, str]  # kind -> registered model version


def resolve_dataset(data_dir: Path) -> dict[str, object]:
    """Check that processed outputs were built from the current raw archive."""
    processed = load_dataset_version(data_dir)
    current = dataset_sha256(data_dir)
    if processed["archive_sha256"] != current:
        raise StaleDatasetError(
            "processed data was built from a different archive; rerun preprocessing"
        )
    return processed


def train_candidates(
    settings: Settings, seed: int, kinds: tuple[str, ...]
) -> TrainingOutcome:
    data_dir = Path(settings.data_dir).resolve()
    version_info = resolve_dataset(data_dir)
    registered: dict[str, str] = {}
    for kind in kinds:
        result = train_and_register(settings, kind, seed)
        registered[kind] = result.version
    return TrainingOutcome(
        dataset_version=str(version_info["dataset_version"]), candidates=registered
    )


__all__ = [
    "StaleDatasetError",
    "TrainingOutcome",
    "resolve_dataset",
    "train_candidates",
]
