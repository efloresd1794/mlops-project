"""Regression metrics and the quality-gate-ready metric record."""

from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

NASA_LATE_DIVISOR = 10.0  # overestimation (prediction > truth) is penalised harder
NASA_EARLY_DIVISOR = 13.0


def nasa_score_mean(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean NASA asymmetric score (Saxena et al., 2008). Lower is better.

    d = prediction - truth. Early predictions (d < 0) cost exp(-d/13) - 1, late
    predictions (d >= 0) cost exp(d/10) - 1. The per-row score is averaged, so
    the value does not grow with the number of rows and can be compared across
    splits. Its scale is not cycles.
    """
    d = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    per_row = np.where(
        d < 0,
        np.exp(-d / NASA_EARLY_DIVISOR) - 1.0,
        np.exp(d / NASA_LATE_DIVISOR) - 1.0,
    )
    return float(per_row.mean())


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """MAE and RMSE in cycles, R², and the mean NASA score. Raises if non-finite."""
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    if not (np.isfinite(y_true).all() and np.isfinite(y_pred).all()):
        raise ValueError("non-finite values in metric inputs")
    metrics = {
        "mae_cycles": float(mean_absolute_error(y_true, y_pred)),
        "rmse_cycles": float(math.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "nasa_score_mean": nasa_score_mean(y_true, y_pred),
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
