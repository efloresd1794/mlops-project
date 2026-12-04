"""Batch scoring with the champion model, written idempotently.

Output path: <root>/<date>/<batch_run_id>/predictions.csv, with metadata.json
written last. metadata.json is the completion marker. A retry with the same
run ID rewrites the same files instead of adding new ones.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient

from aircraft_pm.common.fileio import atomic_write_text
from aircraft_pm.config.settings import Settings
from aircraft_pm.data.validation import read_cmapss_text
from aircraft_pm.features.transform import PreprocessingArtifact, transform
from aircraft_pm.models.experiment import feature_frame
from aircraft_pm.models.validate_candidate import current_champion
from aircraft_pm.pipeline.ingestion import extract_dir
from aircraft_pm.pipeline.preprocessing import PROCESSED_SUBDIR

PREDICTIONS_NAME = "predictions.csv"
METADATA_NAME = "metadata.json"
DEFAULT_BATCH_SIZE = 25


class BatchError(RuntimeError):
    """Raised when batch scoring cannot run safely."""


@dataclass(frozen=True)
class BatchResult:
    output_dir: Path
    rows: int
    model_version: str
    skipped: bool


def score_in_batches(model: Any, features: pd.DataFrame, batch_size: int) -> np.ndarray:
    """Predict in fixed-size chunks. Pure function: testable without MLflow."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    parts = [
        np.asarray(
            model.predict(features.iloc[start : start + batch_size]), dtype=float
        )
        for start in range(0, len(features), batch_size)
    ]
    return np.concatenate(parts) if parts else np.empty(0, dtype=float)


def input_fingerprint(features: pd.DataFrame) -> str:
    """Hash of the scored values and their column names. Same input, same hash."""
    digest = hashlib.sha256()
    digest.update(",".join(map(str, features.columns)).encode("utf-8"))
    digest.update(np.ascontiguousarray(features.to_numpy(dtype=float)).tobytes())
    return digest.hexdigest()


def write_predictions(
    output_dir: Path,
    predictions: pd.DataFrame,
    metadata: dict[str, Any],
) -> bool:
    """Write predictions, then the completion marker.

    Returns False when an identical, complete batch already exists.
    """
    marker = output_dir / METADATA_NAME
    if marker.is_file():
        existing = json.loads(marker.read_text(encoding="utf-8"))
        if (
            existing.get("status") == "complete"
            and existing.get("input_fingerprint") == metadata["input_fingerprint"]
            and existing.get("model_version") == metadata["model_version"]
        ):
            return False
    output_dir.mkdir(parents=True, exist_ok=True)
    marker.unlink(missing_ok=True)  # a partial run must never look complete
    atomic_write_text(output_dir / PREDICTIONS_NAME, predictions.to_csv(index=False))
    atomic_write_text(
        marker,
        json.dumps({**metadata, "status": "complete"}, indent=2, sort_keys=True) + "\n",
    )
    return True


def score_champion(
    settings: Settings,
    batch_date: str,
    batch_run_id: str,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> BatchResult:
    data_dir = Path(settings.data_dir).resolve()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
    name = settings.registered_model_name
    champion = current_champion(client, name, settings.champion_alias)
    if champion is None:
        raise BatchError(f"no champion: alias {settings.champion_alias!r} is not set")
    champion_run = client.get_run(champion.run_id)
    champion_pre = champion_run.data.tags.get("preprocessing_sha256")

    artifact = PreprocessingArtifact.load(
        data_dir / PROCESSED_SUBDIR / "preprocessing.json"
    )
    if champion_pre != artifact.sha256():
        raise BatchError(
            "champion was trained with different preprocessing than the processed data"
        )

    test_raw = read_cmapss_text(extract_dir(data_dir) / "test_FD001.txt")
    features = transform(test_raw, artifact)
    latest = features.groupby("engine_id").tail(1)
    x_latest = feature_frame(latest, artifact)
    if x_latest.isna().any().any():
        raise BatchError("scored inputs contain missing values")

    model = mlflow.sklearn.load_model(f"models:/{name}@{settings.champion_alias}")
    predicted = score_in_batches(model, x_latest, batch_size)
    if not np.isfinite(predicted).all():
        raise BatchError("model produced non-finite predictions")

    predictions = pd.DataFrame(
        {
            "engine_id": latest["engine_id"].to_numpy(),
            "observed_cycle": latest["cycle"].to_numpy(),
            "predicted_rul_cycles": np.round(predicted, 4),
            "model_name": name,
            "model_version": str(champion.version),
            "batch_run_id": batch_run_id,
        }
    ).sort_values("engine_id")

    metadata = {
        "batch_run_id": batch_run_id,
        "batch_date": batch_date,
        "model_name": name,
        "model_version": str(champion.version),
        "model_run_id": champion.run_id,
        "input": "official test split, last observed cycle per engine",
        "rows": int(predictions.shape[0]),
        "batch_size": batch_size,
        "input_fingerprint": input_fingerprint(x_latest),
        "simulated_data": True,
    }
    output_dir = data_dir / "predictions" / batch_date / batch_run_id
    written = write_predictions(output_dir, predictions, metadata)
    return BatchResult(
        output_dir=output_dir,
        rows=int(predictions.shape[0]),
        model_version=str(champion.version),
        skipped=not written,
    )
