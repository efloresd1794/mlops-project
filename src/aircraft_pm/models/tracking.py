"""Train a model, log it to MLflow, and register it as a new model version."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature

from aircraft_pm import __version__
from aircraft_pm.common.revision import code_revision
from aircraft_pm.config.settings import Settings
from aircraft_pm.models.experiment import (
    MODEL_KINDS,
    MODEL_PARAMS,
    PROTOCOL_VERSION,
    VALIDATION_FRACTION,
    evaluate_models,
    feature_frame,
    fit_models,
    prepare,
)

EXPERIMENT_NAME = "aircraft-pm-fd001"
SIGNATURE_SAMPLE_ROWS = 20
# MLflow stores sklearn models with skops and refuses unknown types on load.
# This type is the only one HistGradientBoosting needs. Trusting it is safe
# only for artifacts written by this pipeline to the project's own registry.
# See docs/decisions/0003-model-serialization-trust.md.
SKOPS_TRUSTED_TYPES: tuple[str, ...] = (
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
)


@dataclass(frozen=True)
class RegistrationResult:
    run_id: str
    model_name: str
    version: str
    kind: str
    validation_mae_cycles: float


def dataset_sha256(data_dir: Path) -> str:
    """Archive SHA-256 from the download manifest (the dataset's identity)."""
    manifest = json.loads(
        (data_dir / "manifests" / "cmapss_manifest.json").read_text(encoding="utf-8")
    )
    value = manifest["archive"]["sha256"]
    if not isinstance(value, str):
        raise ValueError("manifest archive sha256 is missing")
    return value


def split_sha256(split_dict: dict[str, object]) -> str:
    """Hash of the train and validation engine IDs. Equal hashes mean equal splits."""
    canonical = json.dumps(
        {
            "train_engines": split_dict["train_engines"],
            "validation_engines": split_dict["validation_engines"],
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def train_and_register(settings: Settings, kind: str, seed: int) -> RegistrationResult:
    if kind not in MODEL_KINDS:
        raise ValueError(f"kind must be one of {MODEL_KINDS}, got {kind!r}")
    data_dir = Path(settings.data_dir).resolve()
    prepared = prepare(data_dir, seed)
    fitted = fit_models(prepared, seed)
    results = evaluate_models(prepared, fitted)

    model = fitted.hgb if kind == "hgb" else fitted.naive
    model_key = "hist_gradient_boosting" if kind == "hgb" else "naive_median"
    val_metrics = results["validation"][model_key]
    test_metrics = results["official_test"][model_key]

    x_val = feature_frame(prepared.validation_features, prepared.artifact)
    sample = x_val.head(SIGNATURE_SAMPLE_ROWS)
    signature = infer_signature(sample, model.predict(sample))

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name=f"{kind}-seed{seed}") as run:
        mlflow.set_tags(
            {
                "model_kind": kind,
                "dataset": "NASA C-MAPSS FD001",
                "simulated_data": "true",
                "validation_protocol": PROTOCOL_VERSION,
                "dataset_sha256": dataset_sha256(data_dir),
                "preprocessing_sha256": prepared.artifact.sha256(),
                "split_sha256": split_sha256(prepared.split.as_dict()),
                "package_version": __version__,
                "code_revision": code_revision(),
            }
        )
        params: dict[str, Any] = {
            "seed": seed,
            "validation_fraction": VALIDATION_FRACTION,
            "n_features": len(prepared.artifact.feature_names),
            "dropped_constant_sensors": ",".join(
                prepared.artifact.dropped_constant_sensors
            ),
            "target_cap": "none",
            "n_train_engines": len(prepared.split.train_engines),
            "n_validation_engines": len(prepared.split.validation_engines),
        }
        if kind == "hgb":
            params.update({f"hgb_{k}": v for k, v in MODEL_PARAMS.items()})
        else:
            params["baseline_strategy"] = "median"
        mlflow.log_params(params)
        mlflow.log_metrics(
            {
                "val_mae_cycles": val_metrics["mae_cycles"],
                "val_rmse_cycles": val_metrics["rmse_cycles"],
                "val_r2": val_metrics["r2"],
                "test_mae_cycles": test_metrics["mae_cycles"],
                "test_rmse_cycles": test_metrics["rmse_cycles"],
                "test_r2": test_metrics["r2"],
            }
        )
        mlflow.log_text(prepared.artifact.to_json(), "preprocessing.json")
        mlflow.log_dict(prepared.split.as_dict(), "split.json")
        model_info = mlflow.sklearn.log_model(
            model,
            name="model",
            signature=signature,
            skops_trusted_types=list(SKOPS_TRUSTED_TYPES),
        )
        registered = mlflow.register_model(
            model_info.model_uri, settings.registered_model_name
        )
        run_id = run.info.run_id

    return RegistrationResult(
        run_id=run_id,
        model_name=settings.registered_model_name,
        version=str(registered.version),
        kind=kind,
        validation_mae_cycles=float(val_metrics["mae_cycles"]),
    )
