"""Prometheus metrics for the prediction API.

Labels are deliberately low-cardinality: route templates (never raw paths),
HTTP methods, status codes, and fixed failure reasons. Request IDs and engine
IDs are never used as labels.
"""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

HTTP_REQUESTS = Counter(
    "aircraft_pm_http_requests_total",
    "HTTP requests handled, by route template, method and status code.",
    ["method", "route", "status"],
)
HTTP_SERVER_ERRORS = Counter(
    "aircraft_pm_http_server_errors_total",
    "HTTP responses with a 5xx status, by route template.",
    ["route"],
)
HTTP_LATENCY = Histogram(
    "aircraft_pm_http_request_duration_seconds",
    "Request latency in seconds, by route template and method.",
    ["method", "route"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)
HTTP_IN_FLIGHT = Gauge(
    "aircraft_pm_http_requests_in_flight",
    "Requests currently being handled.",
)
PREDICTIONS = Counter(
    "aircraft_pm_predictions_total",
    "Engine predictions returned, by endpoint.",
    ["endpoint"],
)
INFERENCE_FAILURES = Counter(
    "aircraft_pm_inference_failures_total",
    "Prediction requests that failed after validation, by reason.",
    ["reason"],
)
MODEL_READY = Gauge(
    "aircraft_pm_model_ready",
    "1 when a champion model is loaded and the service is ready, otherwise 0.",
)
CHAMPION_SWITCHES = Counter(
    "aircraft_pm_champion_switches_total",
    "Times the API switched to a newer champion version without a restart.",
)
MODEL_INFO = Gauge(
    "aircraft_pm_model_info",
    "Loaded champion model. Always 1; the labels carry the version.",
    ["model_name", "model_version"],
)
