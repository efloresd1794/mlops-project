"""Champion loading and single-engine scoring, shared by the API and batch jobs.

The champion is resolved from the registry alias once, then loaded by its
version number, so the model that is served always matches the version reported
in responses even if the alias moves afterwards.

Features are causal: each prediction uses the engine's history up to the
requested cycle. A prediction matches batch scoring only when the history starts
at cycle 1, so callers must send the full history for that guarantee.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient

from aircraft_pm.config.settings import Settings
from aircraft_pm.data.validation import COLUMN_NAMES
from aircraft_pm.features.transform import PreprocessingArtifact, transform
from aircraft_pm.models.experiment import feature_frame
from aircraft_pm.models.validate_candidate import current_champion
from aircraft_pm.pipeline.preprocessing import PROCESSED_SUBDIR

ARTIFACT_NAME = "preprocessing.json"


class ChampionUnavailableError(RuntimeError):
    """No usable champion: alias missing, or preprocessing does not match."""


@dataclass(frozen=True)
class ChampionInfo:
    model_name: str
    model_version: str
    alias: str
    training_run_id: str
    preprocessing_sha256: str


@dataclass(frozen=True)
class LoadedChampion:
    model: Any
    artifact: PreprocessingArtifact
    info: ChampionInfo


@dataclass(frozen=True)
class EnginePrediction:
    engine_id: int
    predicted_rul_cycles: float
    observed_cycle: int
    history_cycles: int
    history_starts_at_cycle_1: bool


def current_champion_version(settings: Settings) -> str | None:
    """Cheap registry lookup: the version behind the alias, or None if unset."""
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
    champion = current_champion(
        client, settings.registered_model_name, settings.champion_alias
    )
    return None if champion is None else str(champion.version)


def load_champion(settings: Settings) -> LoadedChampion:
    """Load the champion model and preprocessing artifact. Call once per process."""
    data_dir = Path(settings.data_dir).resolve()
    artifact_path = data_dir / PROCESSED_SUBDIR / ARTIFACT_NAME
    if not artifact_path.is_file():
        raise ChampionUnavailableError("preprocessing artifact is missing")
    artifact = PreprocessingArtifact.load(artifact_path)

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
    name = settings.registered_model_name
    alias = settings.champion_alias
    champion = current_champion(client, name, alias)
    if champion is None:
        raise ChampionUnavailableError(f"alias {alias!r} is not set")

    run = client.get_run(champion.run_id)
    recorded_sha = run.data.tags.get("preprocessing_sha256")
    if recorded_sha != artifact.sha256():
        raise ChampionUnavailableError(
            "champion was trained with different preprocessing"
        )

    model = mlflow.sklearn.load_model(f"models:/{name}/{champion.version}")
    info = ChampionInfo(
        model_name=name,
        model_version=str(champion.version),
        alias=alias,
        training_run_id=champion.run_id,
        preprocessing_sha256=artifact.sha256(),
    )
    return LoadedChampion(model=model, artifact=artifact, info=info)


def history_frame(
    engine_id: int, cycles: list[int], rows: list[list[float]]
) -> pd.DataFrame:
    """Build a raw C-MAPSS style frame from one engine's observations.

    `rows` holds [setting_1..setting_3, sensor_1..sensor_21] per cycle.
    """
    if not rows or len(rows) != len(cycles):
        raise ValueError("cycles and observation rows must align")
    frame = pd.DataFrame(rows, columns=COLUMN_NAMES[2:])
    frame.insert(0, "cycle", cycles)
    frame.insert(0, "engine_id", engine_id)
    return frame[list(COLUMN_NAMES)]


def predict_engine(champion: LoadedChampion, frame: pd.DataFrame) -> EnginePrediction:
    """Score the latest cycle in `frame`, which must hold a single engine."""
    if frame["engine_id"].nunique() != 1:
        raise ValueError("frame must contain exactly one engine")
    features = transform(frame, champion.artifact)
    latest = features.sort_values("cycle").tail(1)
    x_latest = feature_frame(latest, champion.artifact)
    if x_latest.isna().any().any():
        raise ValueError("observations produced missing feature values")
    predicted = float(np.asarray(champion.model.predict(x_latest), dtype=float)[0])
    if not np.isfinite(predicted):
        raise ValueError("model produced a non-finite prediction")
    first_cycle = int(features["cycle"].min())
    return EnginePrediction(
        engine_id=int(latest["engine_id"].iloc[0]),
        predicted_rul_cycles=round(predicted, 4),
        observed_cycle=int(latest["cycle"].iloc[0]),
        history_cycles=len(features),
        history_starts_at_cycle_1=first_cycle == 1,
    )
