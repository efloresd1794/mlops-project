"""Controlled, SYNTHETIC drift scenario for the monitoring pipeline.

The original test file is never modified. This module writes a separate copy,
`data/synthetic/drift/test_FD001_drifted.txt`, with a documented transformation:

* every kept sensor is shifted up by DRIFT_SIGMAS training standard deviations
  (a sensor-calibration or input-distribution change);
* setting_1 (an operating condition) is shifted up by the same amount.

The copy is then scored by the champion and compared with the original scoring
of the same engines. The report is labeled `"synthetic": true`. It tests the
detection path (does drift get flagged?). It says nothing about real-world
drift, and nothing about model accuracy.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from aircraft_pm.common.fileio import atomic_write_text
from aircraft_pm.config.settings import Settings
from aircraft_pm.data.validation import COLUMN_NAMES, read_cmapss_text
from aircraft_pm.features.transform import PreprocessingArtifact, transform
from aircraft_pm.inference.predictor import LoadedChampion, load_champion
from aircraft_pm.models.experiment import feature_frame
from aircraft_pm.pipeline.ingestion import extract_dir
from aircraft_pm.pipeline.monitoring import (
    MONITORING_CONFIG,
    PredictionReference,
    Thresholds,
    evaluate,
)
from aircraft_pm.pipeline.preprocessing import REFERENCE_NAME

DRIFT_SIGMAS = 2.0
SCENARIO_NAME = "synthetic_drift_scenario"
SOURCE_FILE = "test_FD001.txt"
DRIFTED_FILE = "test_FD001_drifted.txt"
SHIFTED_COLUMNS = ("setting_1", *(f"sensor_{i}" for i in range(1, 22)))


@dataclass(frozen=True)
class DriftSpec:
    sigmas: float
    shifted_columns: tuple[str, ...]

    def describe(self) -> dict[str, Any]:
        return {
            "synthetic": True,
            "transformation": (
                f"add {self.sigmas} x training std to each listed column "
                "(kept sensors and setting_1); other columns unchanged"
            ),
            "shifted_columns": list(self.shifted_columns),
            "sigmas": self.sigmas,
        }


def drift_spec(artifact: PreprocessingArtifact) -> DriftSpec:
    kept = [
        f"sensor_{i}" for i in range(1, 22) if f"sensor_{i}" in artifact.kept_sensors
    ]
    return DriftSpec(sigmas=DRIFT_SIGMAS, shifted_columns=("setting_1", *kept))


def apply_drift(
    raw: pd.DataFrame, spec: DriftSpec, reference: dict[str, Any]
) -> pd.DataFrame:
    """Return a shifted copy of the raw frame. The input frame is not modified."""
    drifted = raw.copy()
    for column in spec.shifted_columns:
        std = float(reference["feature_std"][column])
        drifted[column] = drifted[column].astype(float) + spec.sigmas * std
    return drifted


def write_raw(frame: pd.DataFrame, path: Path) -> None:
    """Write in C-MAPSS layout: whitespace-separated, no header, 26 columns."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = frame[list(COLUMN_NAMES)].to_string(
        header=False, index=False, float_format=lambda v: f"{v:.6f}"
    )
    atomic_write_text(path, text + "\n")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def latest_rows(
    raw: pd.DataFrame, artifact: PreprocessingArtifact
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Feature rows for each engine's last observed cycle (what batch scores)."""
    features = transform(raw, artifact)
    latest = features.groupby("engine_id").tail(1)
    return feature_frame(latest, artifact), latest


def _score(
    champion: LoadedChampion, raw: pd.DataFrame
) -> tuple[pd.DataFrame, np.ndarray]:
    inputs, _ = latest_rows(raw, champion.artifact)
    predictions = np.asarray(champion.model.predict(inputs), dtype=float)
    return inputs, predictions


def run_scenario(settings: Settings, out_dir: Path | None = None) -> dict[str, Any]:
    data_dir = Path(settings.data_dir).resolve()
    reports_dir = Path(settings.reports_dir)
    out_dir = out_dir or data_dir / "synthetic" / "drift"  # never under data/raw
    reference = json.loads(
        (data_dir / "reference" / REFERENCE_NAME).read_text(encoding="utf-8")
    )
    champion = load_champion(settings)
    spec = drift_spec(champion.artifact)

    original_path = extract_dir(data_dir) / SOURCE_FILE
    original_raw = read_cmapss_text(original_path)
    drifted_raw = apply_drift(original_raw, spec, reference)
    drifted_path = out_dir / DRIFTED_FILE
    write_raw(drifted_raw, drifted_path)  # the original file is never written
    if _sha256(original_path) == _sha256(drifted_path):
        raise RuntimeError("drifted copy is identical to the original")

    thresholds = Thresholds.load(MONITORING_CONFIG)
    original_inputs, original_pred = _score(champion, original_raw)
    drifted_inputs, drifted_pred = _score(champion, drifted_raw)

    # Both runs share one reference: the original scoring by this champion.
    prediction_reference = PredictionReference.from_predictions(
        original_pred, champion.info.model_version, "scenario-original"
    )
    common: dict[str, Any] = {
        "model_version": champion.info.model_version,
        "reference": reference,
        "prediction_reference": prediction_reference,
        "thresholds": thresholds,
    }
    original_report = evaluate(
        batch_run_id="scenario-original",
        inputs=original_inputs,
        predictions=original_pred,
        sources={
            "input_reference": "training partition statistics",
            "input_current": f"original {SOURCE_FILE} (unmodified)",
        },
        **common,
    )
    drifted_report = evaluate(
        batch_run_id="scenario-drifted",
        inputs=drifted_inputs,
        predictions=drifted_pred,
        sources={
            "input_reference": "training partition statistics",
            "input_current": f"SYNTHETIC drifted copy {DRIFTED_FILE}",
        },
        **common,
    )

    result: dict[str, Any] = {
        "synthetic": True,
        "label": "SYNTHETIC DRIFT EXPERIMENT. Not measured from real operations.",
        "model_version": champion.info.model_version,
        "drift_spec": spec.describe(),
        "files": {
            "original_sha256": _sha256(original_path),
            "drifted_sha256": _sha256(drifted_path),
            "drifted_path": str(drifted_path),
        },
        "original": original_report.to_dict(),
        "drifted": drifted_report.to_dict(),
        "limitations": [
            "Detection check only: shows the monitor flags a known shift.",
            "No ground truth is used, so model accuracy is not measured.",
        ],
    }
    target = reports_dir / "generated" / "drift" / f"{SCENARIO_NAME}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(target, json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def main() -> int:
    result = run_scenario(Settings())
    for name in ("original", "drifted"):
        report = result[name]
        print(f"[{name}] alerts={len(report['alerts'])}")
        for alert in report["alerts"]:
            print(f"  - {alert}")
    print(f"Synthetic scenario written. Label: {result['label']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
