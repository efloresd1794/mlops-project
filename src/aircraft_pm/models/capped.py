"""Capped-RUL experiment: train on min(RUL, cap) and compare with the uncapped model.

The cap is an experiment parameter (see docs/model-card.md). Both models use the
same split, features, seed, and hyperparameters, so only the target differs.
This experiment is a comparison only. It writes a report and never registers a
model or changes the champion.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sklearn.ensemble import HistGradientBoostingRegressor

from aircraft_pm.common.fileio import atomic_write_text
from aircraft_pm.models.evaluate import regression_metrics
from aircraft_pm.models.experiment import MODEL_PARAMS, feature_frame, prepare

DEFAULT_CAP = 125
REPORT_PATH = Path("reports") / "generated" / "fd001_capped_experiment.json"


def _fit(prepared: Any, seed: int) -> HistGradientBoostingRegressor:
    model = HistGradientBoostingRegressor(random_state=seed, **MODEL_PARAMS)
    model.fit(
        feature_frame(prepared.train_features, prepared.artifact), prepared.train_target
    )
    return model


def run_capped(data_dir: Path, seed: int, cap: int) -> dict[str, Any]:
    capped = prepare(data_dir, seed, cap=cap)
    uncapped = prepare(data_dir, seed)
    capped_model = _fit(capped, seed)
    uncapped_model = _fit(uncapped, seed)

    x_val_c = feature_frame(capped.validation_features, capped.artifact)
    x_test_c = feature_frame(capped.test_features_last, capped.artifact)
    x_val_u = feature_frame(uncapped.validation_features, uncapped.artifact)
    x_test_u = feature_frame(uncapped.test_features_last, uncapped.artifact)
    val_pred_c = capped_model.predict(x_val_c)
    test_pred_c = capped_model.predict(x_test_c)
    val_pred_u = uncapped_model.predict(x_val_u)
    test_pred_u = uncapped_model.predict(x_test_u)

    return {
        "experiment": "capped_rul",
        "comparison_only": True,
        "seed": seed,
        "cap": cap,
        "model_params": MODEL_PARAMS,
        "results": {
            "validation": {
                "capped_model_vs_capped_target": regression_metrics(
                    capped.validation_target, val_pred_c
                ),
                "capped_model_vs_uncapped_target": regression_metrics(
                    uncapped.validation_target, val_pred_c
                ),
                "uncapped_model_vs_uncapped_target": regression_metrics(
                    uncapped.validation_target, val_pred_u
                ),
            },
            "official_test": {
                "capped_model_vs_uncapped_target": regression_metrics(
                    uncapped.test_target_last, test_pred_c
                ),
                "uncapped_model_vs_uncapped_target": regression_metrics(
                    uncapped.test_target_last, test_pred_u
                ),
            },
        },
    }


def write_capped_report(data_dir: Path, seed: int, cap: int) -> dict[str, Any]:
    report = run_capped(data_dir, seed, cap)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(REPORT_PATH, json.dumps(report, indent=2) + "\n")
    print(f"Capped experiment written to {REPORT_PATH}")
    v = report["results"]["validation"]
    print(f"\ncap = {cap} cycles (validation, seed={seed})")
    print(f"{'model / target':<44}{'MAE':>10}{'RMSE':>10}{'R2':>10}")
    for name, m in v.items():
        print(
            f"{name:<44}{m['mae_cycles']:>10.2f}{m['rmse_cycles']:>10.2f}{m['r2']:>10.3f}"
        )
    return report
