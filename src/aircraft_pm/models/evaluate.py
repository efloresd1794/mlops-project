"""Regression metrics and the quality-gate-ready metric record."""

from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """MAE and RMSE in cycles, and R². Raises if any value is non-finite."""
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    if not (np.isfinite(y_true).all() and np.isfinite(y_pred).all()):
        raise ValueError("non-finite values in metric inputs")
    metrics = {
        "mae_cycles": float(mean_absolute_error(y_true, y_pred)),
        "rmse_cycles": float(math.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }
    for name, value in metrics.items():
        if not math.isfinite(value):
            raise ValueError(f"metric {name} is not finite")
    return metrics


def residual_summary(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Error distribution summary: residual = prediction - truth (cycles)."""
    residual = y_pred - y_true
    return {
        "mean": float(residual.mean()),
        "std": float(residual.std()),
        "p05": float(np.percentile(residual, 5)),
        "p50": float(np.percentile(residual, 50)),
        "p95": float(np.percentile(residual, 95)),
    }
