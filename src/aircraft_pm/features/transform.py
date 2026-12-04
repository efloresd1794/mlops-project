"""Fitted feature pipeline shared by training and inference.

Fitting learns only one thing: which sensors are non-constant on the training
partition. Everything else is a fixed, causal function of past observations
within each engine, so the same code runs in training, evaluation, and serving.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd

from aircraft_pm.common.fileio import atomic_write_text
from aircraft_pm.data.validation import COLUMN_NAMES

SETTINGS = ["setting_1", "setting_2", "setting_3"]
ALL_SENSORS = [f"sensor_{i}" for i in range(1, 22)]
ARTIFACT_VERSION = 1


@dataclass(frozen=True)
class FeatureConfig:
    rolling_windows: tuple[int, ...] = (5, 20)
    delta_lag: int = 5


@dataclass(frozen=True)
class PreprocessingArtifact:
    version: int
    config: FeatureConfig
    kept_sensors: tuple[str, ...]
    dropped_constant_sensors: tuple[str, ...]
    feature_names: tuple[str, ...] = field(default=())

    def to_json(self) -> str:
        payload = asdict(self)
        return json.dumps(payload, indent=2, sort_keys=True) + "\n"

    def sha256(self) -> str:
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(path, self.to_json())

    @classmethod
    def load(cls, path: Path) -> PreprocessingArtifact:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if raw["version"] != ARTIFACT_VERSION:
            raise ValueError(
                f"Unsupported preprocessing artifact version {raw['version']}"
            )
        return cls(
            version=raw["version"],
            config=FeatureConfig(
                rolling_windows=tuple(raw["config"]["rolling_windows"]),
                delta_lag=raw["config"]["delta_lag"],
            ),
            kept_sensors=tuple(raw["kept_sensors"]),
            dropped_constant_sensors=tuple(raw["dropped_constant_sensors"]),
            feature_names=tuple(raw["feature_names"]),
        )


def _feature_names(kept: tuple[str, ...], config: FeatureConfig) -> tuple[str, ...]:
    names: list[str] = ["cycle", *SETTINGS, *kept]
    for window in config.rolling_windows:
        for stat in ("mean", "std", "min", "max"):
            names.extend(f"{s}_roll{window}_{stat}" for s in kept)
    names.extend(f"{s}_delta{config.delta_lag}" for s in kept)
    return tuple(names)


def fit_preprocessor(
    train: pd.DataFrame, config: FeatureConfig = FeatureConfig()
) -> PreprocessingArtifact:
    """Learn the kept-sensor list from the training partition only."""
    _check_columns(train)
    # A sensor is constant if it has at most one distinct value. Checking
    # std == 0 is unreliable: identical floats can give a std of ~1e-15.
    distinct = train[ALL_SENSORS].nunique(dropna=False)
    kept = tuple(s for s in ALL_SENSORS if distinct[s] > 1)
    dropped = tuple(s for s in ALL_SENSORS if distinct[s] <= 1)
    return PreprocessingArtifact(
        version=ARTIFACT_VERSION,
        config=config,
        kept_sensors=kept,
        dropped_constant_sensors=dropped,
        feature_names=_feature_names(kept, config),
    )


def transform(frame: pd.DataFrame, artifact: PreprocessingArtifact) -> pd.DataFrame:
    """Build features for each row from that engine's current and past cycles.

    Rows are ordered by (engine_id, cycle) within the output. Rolling windows and
    deltas use only the current and earlier cycles of the same engine (causal).
    Early rows with a shorter history use `min_periods=1`, and deltas before the
    first lag are filled with 0.0 (no change).
    """
    _check_columns(frame)
    ordered = frame.sort_values(["engine_id", "cycle"], kind="mergesort")
    kept = list(artifact.kept_sensors)
    grouped = ordered.groupby("engine_id", sort=False)
    features: dict[str, pd.Series] = {
        "cycle": ordered["cycle"].astype(float),
    }
    for setting in SETTINGS:
        features[setting] = ordered[setting].astype(float)
    for sensor in kept:
        features[sensor] = ordered[sensor].astype(float)

    for window in artifact.config.rolling_windows:
        roller = grouped[kept].rolling(window, min_periods=1)
        means = roller.mean().reset_index(level=0, drop=True)
        stds = roller.std().reset_index(level=0, drop=True).fillna(0.0)
        mins = roller.min().reset_index(level=0, drop=True)
        maxs = roller.max().reset_index(level=0, drop=True)
        for sensor in kept:
            features[f"{sensor}_roll{window}_mean"] = means[sensor]
            features[f"{sensor}_roll{window}_std"] = stds[sensor]
            features[f"{sensor}_roll{window}_min"] = mins[sensor]
            features[f"{sensor}_roll{window}_max"] = maxs[sensor]

    lagged = grouped[kept].diff(artifact.config.delta_lag).fillna(0.0)
    for sensor in kept:
        features[f"{sensor}_delta{artifact.config.delta_lag}"] = lagged[sensor]

    out = pd.DataFrame(features, index=ordered.index)
    out = out[list(artifact.feature_names)]
    out.insert(0, "engine_id", ordered["engine_id"].astype(int))
    return out


def _check_columns(frame: pd.DataFrame) -> None:
    missing = [c for c in COLUMN_NAMES if c not in frame.columns]
    if missing:
        raise ValueError(f"Frame is missing required columns: {missing}")
