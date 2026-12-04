"""Preprocessing task: validate raw data, check quality, and persist outputs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from aircraft_pm.common.fileio import atomic_write_text
from aircraft_pm.data.validation import validate_subset
from aircraft_pm.models.experiment import PreparedData, prepare
from aircraft_pm.pipeline.ingestion import extract_dir, manifest_path

PROCESSED_SUBDIR = Path("processed") / "FD001"
REFERENCE_NAME = "fd001_reference.json"
DATASET_VERSION_NAME = "dataset_version.json"
EXPECTED_TEST_ENGINES = 100


class DataQualityError(RuntimeError):
    """Raised when processed data fails a quality check. Nothing is persisted."""


@dataclass(frozen=True)
class PreprocessResult:
    dataset_version: str
    archive_sha256: str
    preprocessing_sha256: str
    split_sha256: str
    n_features: int
    dropped_constant_sensors: tuple[str, ...]
    output_dir: Path


def _split_hash(split: dict[str, Any]) -> str:
    from aircraft_pm.models.tracking import split_sha256

    return split_sha256(split)


def quality_failures(prepared: PreparedData) -> list[str]:
    """Checks that must pass before data is used for training or scoring."""
    failures: list[str] = []
    for name, frame in (
        ("train", prepared.train_features),
        ("validation", prepared.validation_features),
        ("test_last", prepared.test_features_last),
    ):
        values = frame.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            failures.append(f"{name} features contain non-finite values")
        if frame.shape[0] == 0:
            failures.append(f"{name} features are empty")
    if np.any(prepared.train_target < 0):
        failures.append("training RUL target has negative values")
    if prepared.test_features_last.shape[0] != EXPECTED_TEST_ENGINES:
        failures.append(
            f"expected {EXPECTED_TEST_ENGINES} test engines, found "
            f"{prepared.test_features_last.shape[0]}"
        )
    if set(prepared.split.train_engines) & set(prepared.split.validation_engines):
        failures.append("engine leakage between train and validation partitions")
    return failures


def reference_statistics(prepared: PreparedData) -> dict[str, Any]:
    """Training-partition statistics used by monitoring."""
    features = prepared.train_features[list(prepared.artifact.feature_names)]
    return {
        "subset": "FD001",
        "n_train_rows": int(features.shape[0]),
        "target_mean": float(np.mean(prepared.train_target)),
        "target_std": float(np.std(prepared.train_target)),
        "feature_mean": {k: float(v) for k, v in features.mean().items()},
        "feature_std": {k: float(v) for k, v in features.std(ddof=0).items()},
    }


def run_preprocessing(data_dir: Path, seed: int) -> PreprocessResult:
    """Validate, build features, check quality, and write outputs. Idempotent."""
    raw_dir = extract_dir(data_dir)
    report = validate_subset(raw_dir, "FD001")
    if not report.passed:
        raise DataQualityError("; ".join(report.failures))

    prepared = prepare(data_dir, seed)
    failures = quality_failures(prepared)
    if failures:
        raise DataQualityError("; ".join(failures))

    manifest = json.loads(manifest_path(data_dir).read_text(encoding="utf-8"))
    archive_sha = manifest["archive"]["sha256"]
    artifact_sha = prepared.artifact.sha256()
    split_sha = _split_hash(prepared.split.as_dict())
    version = f"cmapss-fd001-{archive_sha[:12]}"

    out_dir = data_dir / PROCESSED_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)
    prepared.artifact.save(out_dir / "preprocessing.json")
    atomic_write_text(
        out_dir / "split.json",
        json.dumps(prepared.split.as_dict(), indent=2, sort_keys=True) + "\n",
    )
    dataset_version = {
        "dataset_version": version,
        "archive_sha256": archive_sha,
        "preprocessing_sha256": artifact_sha,
        "split_sha256": split_sha,
        "seed": seed,
        "feature_config": {
            "rolling_windows": list(prepared.artifact.config.rolling_windows),
            "delta_lag": prepared.artifact.config.delta_lag,
        },
    }
    atomic_write_text(
        out_dir / DATASET_VERSION_NAME,
        json.dumps(dataset_version, indent=2, sort_keys=True) + "\n",
    )
    reference_dir = data_dir / "reference"
    reference_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        reference_dir / REFERENCE_NAME,
        json.dumps(reference_statistics(prepared), indent=2, sort_keys=True) + "\n",
    )
    return PreprocessResult(
        dataset_version=version,
        archive_sha256=archive_sha,
        preprocessing_sha256=artifact_sha,
        split_sha256=split_sha,
        n_features=len(prepared.artifact.feature_names),
        dropped_constant_sensors=prepared.artifact.dropped_constant_sensors,
        output_dir=out_dir,
    )


def load_dataset_version(data_dir: Path) -> dict[str, Any]:
    path = data_dir / PROCESSED_SUBDIR / DATASET_VERSION_NAME
    if not path.is_file():
        raise DataQualityError("no processed dataset; run the preprocessing DAG first")
    loaded: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return loaded


__all__ = [
    "DataQualityError",
    "PreprocessResult",
    "load_dataset_version",
    "quality_failures",
    "reference_statistics",
    "run_preprocessing",
]
