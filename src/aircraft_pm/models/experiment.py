"""Shared experiment logic: data preparation, model fitting, and evaluation.

Used by the local report command (`make train`) and by the MLflow tracking
code (`make register-candidate`), so both report the same numbers.

Protocol (PROTOCOL_VERSION)
- Target: RUL = last observed cycle of the engine - current cycle (training rows).
- Split: engine-level holdout of the 100 training engines (seeded). Preprocessing,
  constant-sensor selection, and model fitting use the training partition only.
- Validation: all rows of held-out engines. Used for gates and model comparison.
- Official test: one row per test engine (its last observed cycle), labelled by
  RUL_FD001.txt. Reported for information only; never used to pass a gate.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor

from aircraft_pm import __version__
from aircraft_pm.common.fileio import atomic_write_text
from aircraft_pm.data.validation import read_cmapss_text
from aircraft_pm.features.split import EngineSplit, split_engines
from aircraft_pm.features.target import add_training_rul
from aircraft_pm.features.transform import (
    FeatureConfig,
    PreprocessingArtifact,
    fit_preprocessor,
    transform,
)
from aircraft_pm.models.evaluate import regression_metrics, residual_summary

PROTOCOL_VERSION = "fd001-engine-holdout-v1"
VALIDATION_FRACTION = 0.2
MODEL_PARAMS: dict[str, Any] = {
    "max_iter": 300,
    "learning_rate": 0.05,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 40,
    "early_stopping": False,
}
MODEL_KINDS = ("hgb", "naive")


@dataclass(frozen=True)
class PreparedData:
    train_features: pd.DataFrame
    train_target: np.ndarray
    validation_features: pd.DataFrame
    validation_target: np.ndarray
    test_features_last: pd.DataFrame
    test_target_last: np.ndarray
    artifact: PreprocessingArtifact
    split: EngineSplit


@dataclass(frozen=True)
class FittedModels:
    hgb: HistGradientBoostingRegressor
    naive: DummyRegressor


def prepare(
    data_dir: Path,
    seed: int,
    config: FeatureConfig | None = None,
    cap: int | None = None,
) -> PreparedData:
    """Load, split, and transform. `cap` clips all targets (train, val, test)."""
    subset_dir = data_dir / "raw" / "cmapss"
    train_raw = read_cmapss_text(subset_dir / "train_FD001.txt")
    test_raw = read_cmapss_text(subset_dir / "test_FD001.txt")
    rul_labels = pd.read_csv(subset_dir / "RUL_FD001.txt", header=None).iloc[:, 0]

    train_raw = add_training_rul(train_raw, cap)
    split = split_engines(train_raw["engine_id"].to_numpy(), VALIDATION_FRACTION, seed)
    train_part = train_raw[train_raw["engine_id"].isin(split.train_engines)]
    val_part = train_raw[train_raw["engine_id"].isin(split.validation_engines)]

    artifact = fit_preprocessor(train_part, config or FeatureConfig())

    train_features = transform(train_part, artifact)
    validation_features = transform(val_part, artifact)
    train_target = train_part.sort_values(["engine_id", "cycle"])["rul"].to_numpy()
    val_target = val_part.sort_values(["engine_id", "cycle"])["rul"].to_numpy()

    # Test: features at each engine's last observed cycle, labels from RUL file.
    last_rows = transform(test_raw, artifact).groupby("engine_id").tail(1)
    engine_order = sorted(test_raw["engine_id"].unique())
    if len(engine_order) != len(rul_labels):
        raise ValueError("RUL label count does not match test engine count")
    label_by_engine = dict(zip(engine_order, rul_labels.astype(float), strict=True))
    test_target_last = last_rows["engine_id"].map(label_by_engine).to_numpy()
    if cap is not None:
        test_target_last = np.minimum(test_target_last, cap)

    return PreparedData(
        train_features=train_features,
        train_target=train_target,
        validation_features=validation_features,
        validation_target=val_target,
        test_features_last=last_rows,
        test_target_last=test_target_last,
        artifact=artifact,
        split=split,
    )


def feature_frame(
    features: pd.DataFrame, artifact: PreprocessingArtifact
) -> pd.DataFrame:
    """Select model inputs in the artifact's order (training and inference)."""
    return features[list(artifact.feature_names)]


def fit_models(prepared: PreparedData, seed: int) -> FittedModels:
    x_train = feature_frame(prepared.train_features, prepared.artifact)
    hgb = HistGradientBoostingRegressor(random_state=seed, **MODEL_PARAMS)
    hgb.fit(x_train, prepared.train_target)
    naive = DummyRegressor(strategy="median")
    naive.fit(x_train, prepared.train_target)
    return FittedModels(hgb=hgb, naive=naive)


def evaluate_models(prepared: PreparedData, models: FittedModels) -> dict[str, Any]:
    x_val = feature_frame(prepared.validation_features, prepared.artifact)
    x_test = feature_frame(prepared.test_features_last, prepared.artifact)
    results: dict[str, Any] = {"validation": {}, "official_test": {}}
    for name, model in (
        ("naive_median", models.naive),
        ("hist_gradient_boosting", models.hgb),
    ):
        val_pred = model.predict(x_val)
        test_pred = model.predict(x_test)
        results["validation"][name] = regression_metrics(
            prepared.validation_target, val_pred
        )
        results["official_test"][name] = regression_metrics(
            prepared.test_target_last, test_pred
        )
        if name == "hist_gradient_boosting":
            results["validation"]["residuals_hist_gradient_boosting"] = (
                residual_summary(prepared.validation_target, val_pred)
            )
            results["official_test"]["residuals_hist_gradient_boosting"] = (
                residual_summary(prepared.test_target_last, test_pred)
            )
    return results


def run(data_dir: Path, out_dir: Path, seed: int) -> dict[str, Any]:
    """Local run without MLflow: writes split and preprocessing artifacts.

    Returns the report dictionary.
    """
    prepared = prepare(data_dir, seed)
    models = fit_models(prepared, seed)
    results = evaluate_models(prepared, models)

    out_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = out_dir / "preprocessing.json"
    prepared.artifact.save(artifact_path)
    split_path = out_dir / "split.json"
    atomic_write_text(split_path, json.dumps(prepared.split.as_dict(), indent=2) + "\n")

    return {
        "package_version": __version__,
        "protocol_version": PROTOCOL_VERSION,
        "subset": "FD001",
        "seed": seed,
        "target": {"definition": "last_observed_cycle - current_cycle", "cap": None},
        "validation_protocol": "all rows of held-out training engines",
        "test_protocol": "last observed cycle of each official test engine",
        "preprocessing_artifact": {
            "path": str(artifact_path),
            "sha256": prepared.artifact.sha256(),
            "kept_sensors": list(prepared.artifact.kept_sensors),
            "dropped_constant_sensors": list(
                prepared.artifact.dropped_constant_sensors
            ),
            "n_features": len(prepared.artifact.feature_names),
        },
        "split": {
            "path": str(split_path),
            "validation_fraction": VALIDATION_FRACTION,
            "n_train_engines": len(prepared.split.train_engines),
            "n_validation_engines": len(prepared.split.validation_engines),
            "n_train_rows": int(prepared.train_features.shape[0]),
            "n_validation_rows": int(prepared.validation_features.shape[0]),
        },
        "model_params": MODEL_PARAMS,
        "results": results,
    }
