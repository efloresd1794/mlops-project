"""FastAPI prediction service: `/health/*`, `/api/v1/model`, `/api/v1/predict*`.

The champion model is loaded once in the lifespan hook and kept on `app.state`.
It is not reloaded per request. To pick up a new champion, restart the service
(`docker compose restart api`). Readiness stays at 503 until a champion loads.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterable, Iterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

import pandas as pd
from fastapi import APIRouter, FastAPI, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.routing import Match

from aircraft_pm.api.metrics import (
    CHAMPION_SWITCHES,
    HTTP_IN_FLIGHT,
    HTTP_LATENCY,
    HTTP_REQUESTS,
    HTTP_SERVER_ERRORS,
    INFERENCE_FAILURES,
    MODEL_INFO,
    MODEL_READY,
    PREDICTIONS,
)
from aircraft_pm.api.observability import (
    REQUEST_ID_HEADER,
    accept_request_id,
    configure_logging,
    set_request_id,
)
from aircraft_pm.api.schemas import (
    BatchPrediction,
    BatchRequest,
    BatchResponse,
    ErrorResponse,
    LiveResponse,
    ModelResponse,
    PredictionMetadata,
    PredictionResponse,
    PredictRequest,
    ReadyResponse,
)
from aircraft_pm.config.settings import Settings
from aircraft_pm.inference.predictor import (
    ChampionUnavailableError,
    EnginePrediction,
    LoadedChampion,
    current_champion_version,
    history_frame,
    load_champion,
    predict_engine,
)

logger = logging.getLogger("aircraft_pm.api")
API_PREFIX = "/api/v1"
CHAMPION_RETRY_SECONDS = 15.0
READINESS_ROUTE = "/health/ready"

ChampionLoader = Callable[[Settings], LoadedChampion]
VersionLookup = Callable[[Settings], str | None]


class ApiError(Exception):
    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _error_response(
    request: Request,
    status_code: int,
    code: str,
    message: str,
    details: list[dict[str, object]] | None = None,
) -> JSONResponse:
    request_id = getattr(request.state, "request_id", "unknown")
    body = ErrorResponse.model_validate(
        {
            "error": {
                "code": code,
                "message": message,
                "request_id": request_id,
                "details": details,
            }
        }
    )
    return JSONResponse(
        status_code=status_code,
        content=body.model_dump(mode="json"),
        headers={REQUEST_ID_HEADER: request_id},
    )


def _champion(request: Request) -> LoadedChampion:
    champion: LoadedChampion | None = request.app.state.champion
    if champion is None:
        INFERENCE_FAILURES.labels(reason="model_unavailable").inc()
        raise ApiError(503, "model_unavailable", "No champion model is loaded")
    return champion


def _to_frame(body: PredictRequest) -> pd.DataFrame:
    return history_frame(
        body.engine_id,
        [o.cycle for o in body.observations],
        [[*o.settings, *o.sensors] for o in body.observations],
    )


def _score(champion: LoadedChampion, body: PredictRequest) -> EnginePrediction:
    try:
        return predict_engine(champion, _to_frame(body))
    except ValueError as exc:
        # ValueError messages are written by this project and describe the input
        # problem only, so they are safe to return.
        INFERENCE_FAILURES.labels(reason="unprocessable_observations").inc()
        raise ApiError(422, "unprocessable_observations", str(exc)) from exc


def _leaf_routes(routes: Iterable[Any]) -> Iterator[Any]:
    """Yield concrete routes, descending into included routers."""
    for route in routes:
        # FastAPI wraps included routers; their routes live on `original_router`.
        nested = getattr(route, "routes", None)
        if nested is None and hasattr(route, "original_router"):
            nested = route.original_router.routes
        if nested is not None:
            yield from _leaf_routes(nested)
        else:
            yield route


def _route_template(request: Request) -> str:
    """Return the matched route template, or "unmatched" for unknown paths."""
    for route in _leaf_routes(request.app.routes):
        match, _ = route.matches(request.scope)
        if match == Match.FULL:
            return str(getattr(route, "path", "unmatched"))
    return "unmatched"


def _router() -> APIRouter:
    router = APIRouter()

    @router.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @router.get("/health", response_model=LiveResponse, include_in_schema=False)
    @router.get("/health/live", response_model=LiveResponse)
    def live() -> LiveResponse:
        return LiveResponse(status="ok")

    @router.get("/ready", include_in_schema=False)
    @router.get("/health/ready", response_model=ReadyResponse)
    def ready(request: Request) -> Response:
        champion: LoadedChampion | None = request.app.state.champion
        if champion is None:
            return JSONResponse(
                status_code=503,
                content={"status": "not_ready", "reason": "model_unavailable"},
            )
        body = ReadyResponse(status="ready", model_version=champion.info.model_version)
        return JSONResponse(content=body.model_dump())

    @router.get("/model-info", include_in_schema=False)
    @router.get(f"{API_PREFIX}/model", response_model=ModelResponse)
    def model_info(request: Request) -> ModelResponse:
        info = _champion(request).info
        return ModelResponse(
            model_name=info.model_name,
            model_version=info.model_version,
            alias=info.alias,
            training_run_id=info.training_run_id,
            preprocessing_sha256=info.preprocessing_sha256,
            image_digest=request.app.state.image_digest,
        )

    @router.post("/predict", include_in_schema=False)
    @router.post(f"{API_PREFIX}/predict", response_model=PredictionResponse)
    def predict(body: PredictRequest, request: Request) -> PredictionResponse:
        champion = _champion(request)
        result = _score(champion, body)
        PREDICTIONS.labels(endpoint="predict").inc()
        return PredictionResponse(
            request_id=request.state.request_id,
            engine_id=result.engine_id,
            predicted_rul_cycles=result.predicted_rul_cycles,
            model_name=champion.info.model_name,
            model_version=champion.info.model_version,
            prediction_timestamp=_now(),
            metadata=PredictionMetadata(
                observed_cycle=result.observed_cycle,
                history_cycles=result.history_cycles,
                history_starts_at_cycle_1=result.history_starts_at_cycle_1,
                model_alias=champion.info.alias,
                training_run_id=champion.info.training_run_id,
            ),
        )

    @router.post(f"{API_PREFIX}/predict/batch", response_model=BatchResponse)
    def predict_batch(body: BatchRequest, request: Request) -> BatchResponse:
        champion = _champion(request)
        items: list[BatchPrediction] = []
        for index, item in enumerate(body.requests):
            try:
                result = _score(champion, item)
            except ApiError as exc:
                raise ApiError(
                    exc.status_code, exc.code, f"requests[{index}]: {exc.message}"
                ) from exc
            items.append(
                BatchPrediction(
                    engine_id=result.engine_id,
                    predicted_rul_cycles=result.predicted_rul_cycles,
                    observed_cycle=result.observed_cycle,
                    history_cycles=result.history_cycles,
                    history_starts_at_cycle_1=result.history_starts_at_cycle_1,
                )
            )
        PREDICTIONS.labels(endpoint="predict_batch").inc(len(items))
        return BatchResponse(
            request_id=request.state.request_id,
            model_name=champion.info.model_name,
            model_version=champion.info.model_version,
            prediction_timestamp=_now(),
            count=len(items),
            predictions=items,
        )

    return router


def create_app(
    settings: Settings | None = None,
    loader: ChampionLoader = load_champion,
    version_lookup: VersionLookup = current_champion_version,
) -> FastAPI:
    """Build the app. `loader` is injectable so tests can avoid MLflow."""
    resolved = settings or Settings()
    configure_logging(resolved.log_level)
    logger.info("api configured", extra={"image_digest": resolved.image_digest})

    stop = threading.Event()

    def _publish(app: FastAPI, champion: LoadedChampion) -> None:
        previous = app.state.champion
        app.state.champion = champion  # one attribute write: requests see old or new
        info = champion.info
        MODEL_INFO.clear()
        MODEL_INFO.labels(
            model_name=info.model_name, model_version=info.model_version
        ).set(1)
        MODEL_READY.set(1)
        if previous is not None and previous.info.model_version != info.model_version:
            CHAMPION_SWITCHES.inc()
            logger.info(
                "champion switched",
                extra={
                    "previous_version": previous.info.model_version,
                    "model_version": info.model_version,
                },
            )
        else:
            logger.info("champion loaded", extra={"model_version": info.model_version})

    def _watch(app: FastAPI) -> None:
        """Keep the served champion in step with the registry alias.

        Retries quickly while no model is loaded, then polls every
        `champion_poll_seconds`. A failed swap keeps the current model serving.
        """
        while True:
            loaded: LoadedChampion | None = app.state.champion
            interval = (
                CHAMPION_RETRY_SECONDS
                if loaded is None
                else resolved.champion_poll_seconds
            )
            if stop.wait(interval):
                return
            try:
                version = version_lookup(resolved)
                if version is None:
                    logger.warning("champion alias is not set; keeping current model")
                    continue
                if loaded is None or version != loaded.info.model_version:
                    _publish(app, loader(resolved))
            except ChampionUnavailableError as exc:
                logger.warning("champion unavailable: %s", exc)
            except Exception:
                logger.exception("champion refresh failed; keeping current model")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # One synchronous attempt, so a healthy start is deterministic. Failure
        # does not stop the server: the watcher keeps retrying in the background.
        app.state.champion = None
        MODEL_READY.set(0)
        stop.clear()
        try:
            _publish(app, loader(resolved))
        except ChampionUnavailableError as exc:
            logger.warning("champion unavailable: %s", exc)
        except Exception:
            logger.exception("champion load failed; will retry")
        threading.Thread(target=_watch, args=(app,), daemon=True).start()
        try:
            yield
        finally:
            stop.set()
            MODEL_READY.set(0)

    app = FastAPI(
        title="Aircraft PM RUL prediction API",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.champion = None
    app.state.image_digest = resolved.image_digest

    @app.middleware("http")
    async def request_context(request: Request, call_next: Any) -> Response:
        request_id = accept_request_id(request.headers.get(REQUEST_ID_HEADER))
        request.state.request_id = request_id
        set_request_id(request_id)
        route = _route_template(request)
        started = time.perf_counter()
        status = 500  # stays 500 if the handler raises past the exception handlers
        HTTP_IN_FLIGHT.inc()
        try:
            response: Response = await call_next(request)
            status = response.status_code
            response.headers[REQUEST_ID_HEADER] = request_id
            return response
        finally:
            elapsed = time.perf_counter() - started
            HTTP_IN_FLIGHT.dec()
            HTTP_REQUESTS.labels(
                method=request.method, route=route, status=str(status)
            ).inc()
            HTTP_LATENCY.labels(method=request.method, route=route).observe(elapsed)
            # A 503 from readiness means "no model yet" by design, not a server
            # fault, so it must not fire the server-error alert.
            if status >= 500 and route != READINESS_ROUTE:
                HTTP_SERVER_ERRORS.labels(route=route).inc()
            logger.info(
                "request completed",
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "status": status,
                    "duration_ms": round(elapsed * 1000, 2),
                },
            )

    @app.exception_handler(ApiError)
    async def api_error(request: Request, exc: Exception) -> JSONResponse:
        assert isinstance(exc, ApiError)
        return _error_response(request, exc.status_code, exc.code, exc.message)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: Exception) -> JSONResponse:
        assert isinstance(exc, RequestValidationError)
        details = [
            {"loc": list(err["loc"]), "msg": err["msg"], "type": err["type"]}
            for err in jsonable_encoder(exc.errors())
        ]
        return _error_response(
            request,
            422,
            "validation_error",
            "Request payload is invalid",
            details,
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: Exception) -> JSONResponse:
        assert isinstance(exc, StarletteHTTPException)
        code = {404: "not_found", 405: "method_not_allowed"}.get(
            exc.status_code, "http_error"
        )
        return _error_response(request, exc.status_code, code, str(exc.detail))

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception) -> JSONResponse:
        # Full traceback goes to the server log only; clients get a fixed message.
        logger.error("unhandled error", exc_info=exc)
        return _error_response(
            request, 500, "internal_error", "An unexpected error occurred"
        )

    app.include_router(_router())
    return app


# Imported by uvicorn as `aircraft_pm.api.app:app`.
app = create_app()
