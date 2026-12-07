"""Model-family comparison on FD001: naive, HGB, Random Forest, and LightGBM.

Comparison only. The registry protocol and the promoted candidate stay on
HistGradientBoosting (see docs/decisions). Every family uses the same engine
split, features, and seed, and is scored with the same metrics, including the
NASA asymmetric score. Writes reports/generated/fd001_model_comparison.json.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from lightgbm import LGBMRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

from aircraft_pm.common.fileio import atomic_write_text
from aircraft_pm.models.evaluate import regression_metrics
from aircraft_pm.models.experiment import MODEL_PARAMS, feature_frame, prepare

REPORT_PATH = Path("reports") / "generated" / "fd001_model_comparison.json"
RF_PARAMS: dict[str, Any] = {
    "n_estimators": 200,
    "min_samples_leaf": 5,
    "max_features": 0.33,
    "n_jobs": -1,
}
LGBM_PARAMS: dict[str, Any] = {
    "n_estimators": 500,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 40,
    "verbose": -1,
}


def _build(name: str, seed: int) -> Any:
    if name == "naive_median":
        return DummyRegressor(strategy="median")
    if name == "hist_gradient_boosting":
        return HistGradientBoostingRegressor(random_state=seed, **MODEL_PARAMS)
    if name == "random_forest":
        return RandomForestRegressor(random_state=seed, **RF_PARAMS)
    if name == "lightgbm":
        return LGBMRegressor(random_state=seed, **LGBM_PARAMS)
    raise ValueError(f"unknown model family: {name}")


FAMILIES = ("naive_median", "hist_gradient_boosting", "random_forest", "lightgbm")


def run_comparison(data_dir: Path, seed: int) -> dict[str, Any]:
    prepared = prepare(data_dir, seed)
    x_train = feature_frame(prepared.train_features, prepared.artifact)
    x_val = feature_frame(prepared.validation_features, prepared.artifact)
    x_test = feature_frame(prepared.test_features_last, prepared.artifact)

    families: dict[str, Any] = {}
    for name in FAMILIES:
        model = _build(name, seed)
        start = time.perf_counter()
        model.fit(x_train, prepared.train_target)
        train_seconds = time.perf_counter() - start
        families[name] = {
            "training_seconds": round(train_seconds, 3),
            "validation": regression_metrics(
                prepared.validation_target, model.predict(x_val)
            ),
            "official_test": regression_metrics(
                prepared.test_target_last, model.predict(x_test)
            ),
        }
    return {
        "experiment": "model_family_comparison",
        "comparison_only": True,
        "protocol_version": "fd001-engine-holdout-v1",
        "seed": seed,
        "params": {
            "hist_gradient_boosting": MODEL_PARAMS,
            "random_forest": RF_PARAMS,
            "lightgbm": LGBM_PARAMS,
        },
        "families": families,
    }


def write_comparison(data_dir: Path, seed: int) -> dict[str, Any]:
    report = run_comparison(data_dir, seed)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(REPORT_PATH, json.dumps(report, indent=2) + "\n")
    print(f"Comparison written to {REPORT_PATH}")
    for split in ("validation", "official_test"):
        print(f"\n{split} (seed={seed})")
        print(f"{'family':<24}{'MAE':>9}{'RMSE':>9}{'R2':>8}{'NASA':>10}{'fit s':>8}")
        for name, row in report["families"].items():
            m = row[split]
            print(
                f"{name:<24}{m['mae_cycles']:>9.2f}{m['rmse_cycles']:>9.2f}"
                f"{m['r2']:>8.3f}{m['nasa_score_mean']:>10.3f}"
                f"{row['training_seconds']:>8.2f}"
            )
    return report
