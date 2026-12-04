from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aircraft_pm.data.validation import COLUMN_NAMES
from aircraft_pm.features.split import split_engines
from aircraft_pm.features.target import add_training_rul
from aircraft_pm.features.transform import (
    FeatureConfig,
    PreprocessingArtifact,
    fit_preprocessor,
    transform,
)


def _toy(n_engines: int = 4, cycles: int = 12, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for engine in range(1, n_engines + 1):
        length = cycles + engine
        for cycle in range(1, length + 1):
            noise = list(rng.normal(size=21))
            values = [engine, cycle, 0.1, 0.2, 100.0, *noise]
            rows.append(values)
    frame = pd.DataFrame(rows, columns=list(COLUMN_NAMES))
    frame["sensor_2"] = 5.0  # constant sensor -> must be dropped
    return frame


def test_rul_is_last_cycle_minus_current() -> None:
    frame = _toy()
    out = add_training_rul(frame)
    last = frame.groupby("engine_id")["cycle"].transform("max")
    assert (out["rul"] == last - frame["cycle"]).all()
    is_last = out["cycle"] == out.groupby("engine_id")["cycle"].transform("max")
    assert out.loc[is_last, "rul"].eq(0).all()


def test_rul_cap_is_applied_only_when_requested() -> None:
    out = add_training_rul(_toy(), cap=5)
    assert out["rul"].max() <= 5
    assert add_training_rul(_toy())["rul"].max() > 5


def test_constant_sensors_dropped_using_training_only() -> None:
    train = _toy()
    artifact = fit_preprocessor(train)
    assert "sensor_2" in artifact.dropped_constant_sensors
    assert "sensor_2" not in artifact.kept_sensors


def test_constant_detection_ignores_floating_point_noise() -> None:
    """A sensor with one distinct value is constant even if its std is ~1e-15."""
    frame = _toy()
    frame["sensor_3"] = 14.62
    frame["sensor_4"] = np.float64(0.03)
    artifact = fit_preprocessor(frame)
    dropped = set(artifact.dropped_constant_sensors)
    assert {"sensor_3", "sensor_4", "sensor_2"} <= dropped


def test_features_are_causal() -> None:
    """Changing future cycles must not change features at earlier cycles."""
    frame = _toy(n_engines=2, cycles=15)
    artifact = fit_preprocessor(frame)
    base = transform(frame, artifact)

    altered = frame.copy()
    future = altered["cycle"] > 8
    altered.loc[future, [f"sensor_{i}" for i in range(1, 22)]] += 1000.0
    changed = transform(altered, artifact)

    past = frame["cycle"] <= 8
    cols = list(artifact.feature_names)
    np.testing.assert_allclose(
        base.loc[past.to_numpy(), cols].to_numpy(),
        changed.loc[past.to_numpy(), cols].to_numpy(),
    )


def test_transform_is_identical_for_batch_and_single_engine() -> None:
    """Training/serving parity: one engine's features do not depend on the batch."""
    frame = _toy(n_engines=3)
    artifact = fit_preprocessor(frame)
    batch = transform(frame, artifact)
    engine2 = frame[frame["engine_id"] == 2]
    single = transform(engine2, artifact)
    cols = list(artifact.feature_names)
    np.testing.assert_allclose(
        batch.loc[batch["engine_id"] == 2, cols].to_numpy(), single[cols].to_numpy()
    )


def test_feature_names_match_columns_and_artifact_round_trips(tmp_path: Path) -> None:
    frame = _toy()
    artifact = fit_preprocessor(frame, FeatureConfig(rolling_windows=(3,), delta_lag=2))
    out = transform(frame, artifact)
    assert list(out.columns[1:]) == list(artifact.feature_names)
    path = tmp_path / "preprocessing.json"
    artifact.save(path)
    loaded = PreprocessingArtifact.load(path)
    assert loaded == artifact
    assert loaded.sha256() == artifact.sha256()


def test_split_is_engine_disjoint_and_reproducible() -> None:
    ids = np.repeat(np.arange(1, 101), 5)
    a = split_engines(ids, 0.2, seed=42)
    b = split_engines(ids, 0.2, seed=42)
    c = split_engines(ids, 0.2, seed=7)
    assert a == b
    assert set(a.train_engines).isdisjoint(a.validation_engines)
    assert len(a.validation_engines) == 20
    assert a != c


@pytest.mark.parametrize("fraction", [0.0, 1.0, -0.1])
def test_split_rejects_bad_fraction(fraction: float) -> None:
    with pytest.raises(ValueError):
        split_engines(np.arange(10), fraction, seed=1)
