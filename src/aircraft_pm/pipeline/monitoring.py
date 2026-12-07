"""Monitoring for a scored batch: data quality, input drift, and prediction drift.

Three different things are checked, and the report keeps them separate:

* **Data quality**: missing or non-finite values in the scored features.
* **Input (data) drift**: per-feature mean shift against the training
  reference (`reference/fd001_reference.json`), in units of training std.
* **Prediction drift**: shift of the mean predicted RUL against a *prediction
  reference*. That reference is the first complete batch scored by the same
  champion version, stored in `reference/prediction_reference.json`. Comparing
  like with like avoids the false alarms of comparing last-observed-cycle
  predictions with final-cycle validation predictions.

Nothing here measures model accuracy. Scored engines have no ground truth in
this pipeline, so concept or performance degradation is not assessed.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from aircraft_pm.common.fileio import atomic_write_text
from aircraft_pm.pipeline.batch import METADATA_NAME, PREDICTIONS_NAME
from aircraft_pm.pipeline.retraining import open_request

logger = logging.getLogger(__name__)
MONITORING_CONFIG = Path("configs") / "monitoring.yaml"
PREDICTION_REFERENCE_NAME = "prediction_reference.json"


@dataclass(frozen=True)
class Thresholds:
    max_feature_z_shift: float
    max_prediction_mean_shift_cycles: float
    max_missing_fraction: float

    @classmethod
    def load(cls, path: Path) -> Thresholds:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        return cls(
            max_feature_z_shift=float(raw["input_drift"]["max_feature_z_shift"]),
            max_prediction_mean_shift_cycles=float(
                raw["prediction_drift"]["max_prediction_mean_shift_cycles"]
            ),
            max_missing_fraction=float(raw["data_quality"]["max_missing_fraction"]),
        )


@dataclass(frozen=True)
class PredictionReference:
    model_version: str
    batch_run_id: str
    mean_rul_cycles: float
    std_rul_cycles: float
    rows: int
    established_at_utc: str

    @classmethod
    def from_predictions(
        cls, predictions: np.ndarray, model_version: str, batch_run_id: str
    ) -> PredictionReference:
        return cls(
            model_version=model_version,
            batch_run_id=batch_run_id,
            mean_rul_cycles=float(np.mean(predictions)),
            std_rul_cycles=float(np.std(predictions)),
            rows=int(predictions.size),
            established_at_utc=datetime.now(UTC).isoformat(timespec="seconds"),
        )


@dataclass
class MonitoringReport:
    batch_run_id: str
    generated_at_utc: str
    thresholds: dict[str, float]
    sources: dict[str, str]
    data_quality: dict[str, float]
    prediction: dict[str, Any]
    input_drift: dict[str, Any] = field(default_factory=dict)
    alerts: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate(
    *,
    batch_run_id: str,
    model_version: str,
    inputs: pd.DataFrame,
    predictions: np.ndarray,
    reference: dict[str, Any],
    prediction_reference: PredictionReference | None,
    thresholds: Thresholds,
    sources: dict[str, str],
) -> MonitoringReport:
    """Compute statistics and alerts. Pure function: no file or network access.

    `inputs` holds the feature rows that were scored (one per engine), so the
    drift comparison covers exactly what the model saw.
    """
    feature_means = reference["feature_mean"]
    feature_stds = reference["feature_std"]
    values = inputs.to_numpy(dtype=float)
    missing = float(np.count_nonzero(~np.isfinite(values)))
    missing_fraction = missing / (float(values.size) or 1.0)

    shifts: dict[str, float] = {}
    for name, ref_mean in feature_means.items():
        if name not in inputs.columns:
            continue
        std = float(feature_stds[name])
        if std <= 0:
            continue
        shifts[name] = abs(float(inputs[name].mean()) - float(ref_mean)) / std
    worst_feature, worst_z = (
        max(shifts.items(), key=lambda kv: kv[1]) if shifts else ("", 0.0)
    )

    prediction_mean = float(np.mean(predictions)) if predictions.size else float("nan")
    prediction_block: dict[str, Any] = {
        "model_version": model_version,
        "mean_rul_cycles": prediction_mean,
        "rows": int(predictions.size),
    }
    notes: list[str] = []
    prediction_shift: float | None = None
    if prediction_reference is None:
        notes.append("prediction reference established from this batch; no shift yet")
    elif prediction_reference.model_version != model_version:
        notes.append(
            f"champion changed (reference v{prediction_reference.model_version}, "
            f"current v{model_version}); prediction shift not compared"
        )
        prediction_block["reference_model_version"] = prediction_reference.model_version
    else:
        prediction_shift = abs(prediction_mean - prediction_reference.mean_rul_cycles)
        prediction_block["reference_mean_rul_cycles"] = (
            prediction_reference.mean_rul_cycles
        )
        prediction_block["mean_shift_cycles"] = prediction_shift

    report = MonitoringReport(
        batch_run_id=batch_run_id,
        generated_at_utc=datetime.now(UTC).isoformat(timespec="seconds"),
        thresholds=asdict(thresholds),
        sources=sources,
        data_quality={
            "missing_fraction": missing_fraction,
            "scored_rows": float(len(inputs)),
        },
        prediction=prediction_block,
        input_drift={"worst_feature": worst_feature, "max_feature_z_shift": worst_z},
        notes=notes,
    )

    if missing_fraction > thresholds.max_missing_fraction:
        report.alerts.append(
            f"data quality: missing fraction {missing_fraction:.4f} > "
            f"{thresholds.max_missing_fraction}"
        )
    if worst_z > thresholds.max_feature_z_shift:
        report.alerts.append(
            f"input drift: feature {worst_feature} z-shift {worst_z:.2f} > "
            f"{thresholds.max_feature_z_shift}"
        )
    if (
        prediction_shift is not None
        and prediction_shift > thresholds.max_prediction_mean_shift_cycles
    ):
        report.alerts.append(
            f"prediction drift: mean RUL shifted {prediction_shift:.2f} cycles > "
            f"{thresholds.max_prediction_mean_shift_cycles}"
        )
    for alert in report.alerts:
        logger.warning("MONITORING ALERT: %s", alert)
    return report


def write_report(report: MonitoringReport, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        path,
        json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n",
    )


def read_batch(batch_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    metadata = json.loads((batch_dir / METADATA_NAME).read_text(encoding="utf-8"))
    if metadata.get("status") != "complete":
        raise ValueError(f"batch {batch_dir} is not complete")
    predictions = pd.read_csv(batch_dir / PREDICTIONS_NAME)
    return predictions, metadata


def resolve_prediction_reference(
    existing: PredictionReference | None,
    values: np.ndarray,
    model_version: str,
    batch_run_id: str,
) -> tuple[PredictionReference, bool]:
    """Pick the prediction reference for this batch. Returns (reference, reset).

    The reference belongs to one champion version. If none exists, or the
    champion changed, this batch becomes the new baseline (reset=True), so
    predictions are never compared across model versions.
    """
    if existing is not None and existing.model_version == model_version:
        return existing, False
    return (
        PredictionReference.from_predictions(values, model_version, batch_run_id),
        True,
    )


def load_prediction_reference(path: Path) -> PredictionReference | None:
    if not path.is_file():
        return None
    return PredictionReference(**json.loads(path.read_text(encoding="utf-8")))


def save_prediction_reference(path: Path, reference: PredictionReference) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        path, json.dumps(asdict(reference), indent=2, sort_keys=True) + "\n"
    )


def run_monitoring(
    settings: Any, batch_dir: Path, thresholds_path: Path = MONITORING_CONFIG
) -> MonitoringReport:
    """Monitor one completed batch. Needs no MLflow: the batch records its model."""
    from aircraft_pm.data.validation import read_cmapss_text
    from aircraft_pm.features.transform import PreprocessingArtifact, transform
    from aircraft_pm.models.experiment import feature_frame
    from aircraft_pm.pipeline.ingestion import extract_dir
    from aircraft_pm.pipeline.preprocessing import PROCESSED_SUBDIR, REFERENCE_NAME

    data_dir = Path(settings.data_dir).resolve()
    predictions, metadata = read_batch(batch_dir)
    reference = json.loads(
        (data_dir / "reference" / REFERENCE_NAME).read_text(encoding="utf-8")
    )
    artifact = PreprocessingArtifact.load(
        data_dir / PROCESSED_SUBDIR / "preprocessing.json"
    )
    model_version = str(metadata["model_version"])
    batch_run_id = str(metadata["batch_run_id"])

    # Scored rows: the last observed cycle per engine, the same rows the batch scored.
    test_raw = read_cmapss_text(extract_dir(data_dir) / "test_FD001.txt")
    features = transform(test_raw, artifact)
    scored = feature_frame(features.groupby("engine_id").tail(1), artifact)

    reference_path = data_dir / "reference" / PREDICTION_REFERENCE_NAME
    values = predictions["predicted_rul_cycles"].to_numpy(dtype=float)
    existing = load_prediction_reference(reference_path)
    prediction_reference, reset = resolve_prediction_reference(
        existing, values, model_version, batch_run_id
    )
    if reset:
        save_prediction_reference(reference_path, prediction_reference)

    report = evaluate(
        batch_run_id=batch_run_id,
        model_version=model_version,
        inputs=scored,
        predictions=values,
        reference=reference,
        prediction_reference=None if reset else prediction_reference,
        thresholds=Thresholds.load(thresholds_path),
        sources={
            "input_reference": "training partition statistics (fd001_reference.json)",
            "input_current": f"scored batch {batch_run_id}",
            "prediction_reference": (
                f"batch {prediction_reference.batch_run_id} "
                f"(champion v{prediction_reference.model_version})"
            ),
        },
    )
    report_path = (
        Path(settings.reports_dir) / "generated" / "monitoring" / f"{batch_run_id}.json"
    )
    write_report(report, report_path)
    # Alerts open a review request. Nothing is retrained until a person approves it.
    open_request(Path(settings.reports_dir), batch_run_id, report.alerts, report_path)
    return report
