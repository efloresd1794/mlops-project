"""Operational cost of the champion model: training time, size, latency, throughput.

Measures the in-process scikit-learn model on this machine. It does not include
HTTP, JSON, or container overhead, so it is a lower bound for the API path. The
numbers depend on the hardware, so the report records the machine.
Writes reports/generated/fd001_benchmark.json.
"""

from __future__ import annotations

import json
import os
import pickle
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from aircraft_pm.common.fileio import atomic_write_text
from aircraft_pm.models.experiment import MODEL_PARAMS, feature_frame, prepare

REPORT_PATH = Path("reports") / "generated" / "fd001_benchmark.json"
LATENCY_CALLS = 300
LATENCY_WARMUP = 20
THROUGHPUT_REPEATS = 5


def _ms(seconds: float) -> float:
    return round(seconds * 1000.0, 4)


def run_benchmark(data_dir: Path, seed: int) -> dict[str, Any]:
    prepared = prepare(data_dir, seed)
    x_train = feature_frame(prepared.train_features, prepared.artifact)
    x_val = feature_frame(prepared.validation_features, prepared.artifact)

    model = HistGradientBoostingRegressor(random_state=seed, **MODEL_PARAMS)
    start = time.perf_counter()
    model.fit(x_train, prepared.train_target)
    train_seconds = time.perf_counter() - start

    model_bytes = len(pickle.dumps(model))

    # Single-row latency: one call per observation, as a scoring request would be.
    rows = [x_val.iloc[[i]] for i in range(min(LATENCY_CALLS, len(x_val)))]
    for row in rows[:LATENCY_WARMUP]:
        model.predict(row)
    timings: list[float] = []
    for row in rows:
        t0 = time.perf_counter()
        model.predict(row)
        timings.append(time.perf_counter() - t0)
    lat = np.asarray(timings)

    # Batch throughput: the whole validation partition in one call, median of repeats.
    batch_times: list[float] = []
    for _ in range(THROUGHPUT_REPEATS):
        t0 = time.perf_counter()
        model.predict(x_val)
        batch_times.append(time.perf_counter() - t0)
    batch_median = float(np.median(batch_times))

    return {
        "experiment": "operational_cost",
        "seed": seed,
        "model": "hist_gradient_boosting",
        "model_params": MODEL_PARAMS,
        "n_features": int(x_train.shape[1]),
        "training_rows": int(x_train.shape[0]),
        "training_seconds": round(train_seconds, 3),
        "model_size_bytes_pickle": model_bytes,
        "single_row_latency_ms": {
            "calls": len(rows),
            "p50": _ms(float(np.percentile(lat, 50))),
            "p95": _ms(float(np.percentile(lat, 95))),
            "p99": _ms(float(np.percentile(lat, 99))),
            "mean": _ms(float(lat.mean())),
        },
        "batch_throughput": {
            "rows": int(x_val.shape[0]),
            "repeats": THROUGHPUT_REPEATS,
            "median_seconds": round(batch_median, 4),
            "rows_per_second": round(x_val.shape[0] / batch_median, 1),
        },
        "machine": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
        },
        "scope": (
            "in-process scikit-learn predict; excludes HTTP, JSON, container overhead"
        ),
    }


def write_benchmark(data_dir: Path, seed: int) -> dict[str, Any]:
    report = run_benchmark(data_dir, seed)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(REPORT_PATH, json.dumps(report, indent=2) + "\n")
    lat = report["single_row_latency_ms"]
    thr = report["batch_throughput"]
    print(f"Benchmark written to {REPORT_PATH}")
    print(f"training: {report['training_seconds']} s on {report['training_rows']} rows")
    print(f"model size (pickle): {report['model_size_bytes_pickle'] / 1024:.1f} KiB")
    print(f"single-row latency: p50 {lat['p50']} ms, p95 {lat['p95']} ms")
    print(f"batch throughput: {thr['rows_per_second']} rows/s")
    return report
