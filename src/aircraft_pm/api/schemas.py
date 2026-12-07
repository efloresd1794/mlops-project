"""Request and response models for the prediction API (`/api/v1`).

Limits are enforced here so oversized or malformed payloads are rejected before
any model work happens. The range checks are coarse guards against corrupt
input, not learned bounds from the training data.
"""

from __future__ import annotations

from itertools import pairwise
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SENSOR_COUNT = 21
MAX_HISTORY_CYCLES = 500
MAX_BATCH_REQUESTS = 50
MAX_BATCH_OBSERVATIONS = 5000
SETTING_ABS_LIMIT = 1000.0
SENSOR_ABS_LIMIT = 10000.0

FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]


class Observation(BaseModel):
    """One engine cycle: three operating settings and 21 sensor readings."""

    model_config = ConfigDict(extra="forbid")

    cycle: int = Field(ge=1, le=100000)
    settings: list[FiniteFloat] = Field(min_length=3, max_length=3)
    sensors: list[FiniteFloat] = Field(min_length=SENSOR_COUNT, max_length=SENSOR_COUNT)

    @model_validator(mode="after")
    def _check_ranges(self) -> Observation:
        if any(abs(v) > SETTING_ABS_LIMIT for v in self.settings):
            raise ValueError(f"settings must be within ±{SETTING_ABS_LIMIT:g}")
        if any(abs(v) > SENSOR_ABS_LIMIT for v in self.sensors):
            raise ValueError(f"sensors must be within ±{SENSOR_ABS_LIMIT:g}")
        return self


class PredictRequest(BaseModel):
    """An engine's history, oldest first, ending at the cycle to predict."""

    model_config = ConfigDict(extra="forbid")

    engine_id: int = Field(ge=1, le=1_000_000)
    observations: list[Observation] = Field(min_length=1, max_length=MAX_HISTORY_CYCLES)

    @model_validator(mode="after")
    def _check_cycles(self) -> PredictRequest:
        cycles = [o.cycle for o in self.observations]
        if any(later <= earlier for earlier, later in pairwise(cycles)):
            raise ValueError("observation cycles must be strictly increasing")
        return self


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requests: list[PredictRequest] = Field(min_length=1, max_length=MAX_BATCH_REQUESTS)

    @model_validator(mode="after")
    def _check_total(self) -> BatchRequest:
        total = sum(len(r.observations) for r in self.requests)
        if total > MAX_BATCH_OBSERVATIONS:
            raise ValueError(
                f"batch may contain at most {MAX_BATCH_OBSERVATIONS} observations"
            )
        return self


class PredictionMetadata(BaseModel):
    observed_cycle: int
    history_cycles: int
    history_starts_at_cycle_1: bool
    model_alias: str
    training_run_id: str


class PredictionResponse(BaseModel):
    request_id: str
    engine_id: int
    predicted_rul_cycles: float
    model_name: str
    model_version: str
    prediction_timestamp: str
    metadata: PredictionMetadata


class BatchPrediction(BaseModel):
    engine_id: int
    predicted_rul_cycles: float
    observed_cycle: int
    history_cycles: int
    history_starts_at_cycle_1: bool


class BatchResponse(BaseModel):
    request_id: str
    model_name: str
    model_version: str
    prediction_timestamp: str
    count: int
    predictions: list[BatchPrediction]


class ModelResponse(BaseModel):
    model_name: str
    model_version: str
    alias: str
    training_run_id: str
    preprocessing_sha256: str
    # Local image ID of the API container ("unknown" when not run through make).
    image_digest: str


class LiveResponse(BaseModel):
    status: Literal["ok"]


class ReadyResponse(BaseModel):
    status: Literal["ready"]
    model_version: str


class ErrorDetail(BaseModel):
    code: str
    message: str
    request_id: str
    details: list[dict[str, object]] | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail
