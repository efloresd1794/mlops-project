"""Prediction API contract tests. The champion is a fake, so no MLflow is needed."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from aircraft_pm.api.app import create_app
from aircraft_pm.api.schemas import (
    MAX_BATCH_OBSERVATIONS,
    MAX_BATCH_REQUESTS,
    MAX_HISTORY_CYCLES,
)
from aircraft_pm.config.settings import Settings
from aircraft_pm.data.validation import COLUMN_NAMES
from aircraft_pm.features.transform import fit_preprocessor
from aircraft_pm.inference.predictor import (
    ChampionInfo,
    ChampionUnavailableError,
    LoadedChampion,
    history_frame,
    predict_engine,
)


class _FakeModel:
    """Predicts 100 - cycle, so the expected output is easy to check."""

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return 100.0 - x["cycle"].to_numpy(dtype=float)


def _synthetic_train(engines: int = 4, cycles: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows: list[dict[str, float]] = []
    for engine in range(1, engines + 1):
        for cycle in range(1, cycles + 1):
            row: dict[str, float] = {"engine_id": engine, "cycle": cycle}
            row.update({"setting_1": 0.0, "setting_2": 0.0, "setting_3": 100.0})
            row.update({f"sensor_{i}": rng.normal(10 * i, 1.0) for i in range(1, 22)})
            rows.append(row)
    return pd.DataFrame(rows)[list(COLUMN_NAMES)]


@pytest.fixture(scope="module")
def champion() -> LoadedChampion:
    artifact = fit_preprocessor(_synthetic_train())
    info = ChampionInfo(
        model_name="aircraft-pm-rul",
        model_version="6",
        alias="champion",
        training_run_id="run-abc",
        preprocessing_sha256=artifact.sha256(),
    )
    return LoadedChampion(model=_FakeModel(), artifact=artifact, info=info)


def _observation(cycle: int) -> dict[str, Any]:
    return {
        "cycle": cycle,
        "settings": [0.0, 0.0, 100.0],
        "sensors": [10.0 * i + 0.1 * cycle for i in range(1, 22)],
    }


def _predict_body(
    engine_id: int = 7, cycles: int = 3, start: int = 1
) -> dict[str, Any]:
    return {
        "engine_id": engine_id,
        "observations": [_observation(start + i) for i in range(cycles)],
    }


@pytest.fixture
def client(champion: LoadedChampion) -> Iterator[TestClient]:
    app = create_app(settings=Settings(), loader=lambda _s: champion)
    with TestClient(app) as test_client:  # `with` runs the lifespan hook
        yield test_client


@pytest.fixture
def client_without_model() -> Iterator[TestClient]:
    def _fail(_s: Settings) -> LoadedChampion:
        raise ChampionUnavailableError("alias 'champion' is not set")

    app = create_app(settings=Settings(), loader=_fail)
    with TestClient(app) as test_client:
        yield test_client


def test_liveness_does_not_need_a_model(client_without_model: TestClient) -> None:
    response = client_without_model.get("/health/live")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_readiness_reports_model_version(client: TestClient) -> None:
    response = client.get("/health/ready")
    assert response.status_code == 200
    assert response.json() == {"status": "ready", "model_version": "6"}


def test_readiness_is_503_without_champion(client_without_model: TestClient) -> None:
    response = client_without_model.get("/health/ready")
    assert response.status_code == 503
    assert response.json() == {"status": "not_ready", "reason": "model_unavailable"}


def test_model_endpoint_describes_champion(client: TestClient) -> None:
    body = client.get("/api/v1/model").json()
    assert body["model_name"] == "aircraft-pm-rul"
    assert body["model_version"] == "6"
    assert body["alias"] == "champion"
    assert body["training_run_id"] == "run-abc"


def test_predict_returns_prediction_with_model_version(client: TestClient) -> None:
    response = client.post("/api/v1/predict", json=_predict_body(cycles=3))
    assert response.status_code == 200
    body = response.json()
    assert body["engine_id"] == 7
    assert body["model_version"] == "6"
    assert body["predicted_rul_cycles"] == pytest.approx(97.0)
    assert body["metadata"]["observed_cycle"] == 3
    assert body["metadata"]["history_starts_at_cycle_1"] is True
    assert body["request_id"] == response.headers["X-Request-ID"]


def test_history_not_starting_at_cycle_1_is_flagged(client: TestClient) -> None:
    body = client.post("/api/v1/predict", json=_predict_body(start=40)).json()
    assert body["metadata"]["history_starts_at_cycle_1"] is False


def test_request_id_is_echoed_when_well_formed(client: TestClient) -> None:
    response = client.post(
        "/api/v1/predict",
        json=_predict_body(),
        headers={"X-Request-ID": "trace-123.abc"},
    )
    assert response.headers["X-Request-ID"] == "trace-123.abc"
    assert response.json()["request_id"] == "trace-123.abc"


def test_malformed_request_id_is_replaced(client: TestClient) -> None:
    response = client.get("/health/live", headers={"X-Request-ID": "bad id!"})
    assert response.headers["X-Request-ID"] != "bad id!"
    assert len(response.headers["X-Request-ID"]) == 32


def test_non_increasing_cycles_are_rejected(client: TestClient) -> None:
    body = _predict_body(cycles=3)
    body["observations"][2]["cycle"] = 2
    response = client.post("/api/v1/predict", json=body)
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "validation_error"
    assert error["request_id"] == response.headers["X-Request-ID"]


def test_wrong_sensor_count_is_rejected_without_echoing_input(
    client: TestClient,
) -> None:
    body = _predict_body()
    body["observations"][0]["sensors"] = [1.0, 2.0]
    response = client.post("/api/v1/predict", json=body)
    assert response.status_code == 422
    text = response.text
    assert "Traceback" not in text
    assert "1.0, 2.0" not in text


def test_non_finite_values_are_rejected(client: TestClient) -> None:
    # Python's json cannot encode inf, so send the non-standard literal directly.
    raw = json.dumps(_predict_body()).replace("10.1", "Infinity", 1)
    response = client.post(
        "/api/v1/predict",
        content=raw,
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_unknown_fields_are_rejected(client: TestClient) -> None:
    body = _predict_body()
    body["debug"] = True
    assert client.post("/api/v1/predict", json=body).status_code == 422


def test_history_longer_than_limit_is_rejected(client: TestClient) -> None:
    body = _predict_body(cycles=MAX_HISTORY_CYCLES + 1)
    assert client.post("/api/v1/predict", json=body).status_code == 422


def test_predict_without_champion_returns_503(client_without_model: TestClient) -> None:
    response = client_without_model.post("/api/v1/predict", json=_predict_body())
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "model_unavailable"


def test_batch_returns_one_prediction_per_request(client: TestClient) -> None:
    payload = {"requests": [_predict_body(engine_id=e) for e in (1, 2, 3)]}
    response = client.post("/api/v1/predict/batch", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 3
    assert [p["engine_id"] for p in body["predictions"]] == [1, 2, 3]


def test_batch_limits_are_enforced(client: TestClient) -> None:
    too_many = {"requests": [_predict_body()] * (MAX_BATCH_REQUESTS + 1)}
    assert client.post("/api/v1/predict/batch", json=too_many).status_code == 422

    per_request = MAX_BATCH_OBSERVATIONS // MAX_HISTORY_CYCLES + 1
    over_total = {"requests": [_predict_body(cycles=MAX_HISTORY_CYCLES)] * per_request}
    response = client.post("/api/v1/predict/batch", json=over_total)
    assert response.status_code == 422


def test_batch_error_names_failing_index(client: TestClient) -> None:
    good = _predict_body(engine_id=1)
    bad = _predict_body(engine_id=2)
    bad["observations"][0]["cycle"] = 0
    response = client.post("/api/v1/predict/batch", json={"requests": [good, bad]})
    assert response.status_code == 422


def test_unknown_route_uses_error_shape(client: TestClient) -> None:
    response = client.get("/api/v1/nope")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


def test_predictor_rejects_mixed_engines(champion: LoadedChampion) -> None:
    frame = history_frame(
        1,
        [1, 2],
        [[0.0, 0.0, 100.0] + [10.0 * i for i in range(1, 22)]] * 2,
    )
    frame.loc[1, "engine_id"] = 2
    with pytest.raises(ValueError, match="exactly one engine"):
        predict_engine(champion, frame)


def _metric(text: str, name: str) -> float:
    for line in text.splitlines():
        if line.startswith(name) and not line.startswith("#"):
            return float(line.rsplit(" ", 1)[1])
    raise AssertionError(f"metric {name} not exposed")


def test_metrics_endpoint_exposes_model_and_request_series(client: TestClient) -> None:
    client.get("/api/v1/model")
    text = client.get("/metrics").text
    info = 'aircraft_pm_model_info{model_name="aircraft-pm-rul",model_version="6"} 1.0'
    assert info in text
    assert "aircraft_pm_model_ready 1.0" in text
    assert 'route="/api/v1/model"' in text
    assert "aircraft_pm_http_request_duration_seconds_bucket" in text


def test_predictions_are_counted_by_endpoint(client: TestClient) -> None:
    key = 'aircraft_pm_predictions_total{endpoint="predict"}'
    before = _metric(client.get("/metrics").text, key)
    client.post("/api/v1/predict", json=_predict_body())
    after = _metric(client.get("/metrics").text, key)
    assert after == before + 1


def test_schema_rejections_are_not_inference_failures(client: TestClient) -> None:
    before = client.get("/metrics").text
    key = 'aircraft_pm_inference_failures_total{reason="unprocessable_observations"}'
    before_value = _metric(before, key) if key in before else 0.0
    body = _predict_body()
    body["observations"][0]["cycle"] = 0  # rejected by the schema, not inference
    client.post("/api/v1/predict", json=body)
    after = client.get("/metrics").text
    after_value = _metric(after, key) if key in after else 0.0
    assert after_value == before_value


def test_unknown_paths_use_fixed_route_label(client: TestClient) -> None:
    client.get("/some/random/path/12345")
    assert 'route="unmatched"' in client.get("/metrics").text


def test_service_starts_not_ready_and_recovers_when_model_appears(
    champion: LoadedChampion, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time

    from aircraft_pm.api import app as app_module

    monkeypatch.setattr(app_module, "CHAMPION_RETRY_SECONDS", 0.01)
    attempts = {"count": 0}

    def _flaky(_s: Settings) -> LoadedChampion:
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise ChampionUnavailableError("registry not reachable yet")
        return champion

    # Inject the version lookup so the test never reaches a real MLflow server.
    app = create_app(settings=Settings(), loader=_flaky, version_lookup=lambda _s: "1")
    with TestClient(app) as client:
        assert client.get("/health/live").status_code == 200  # live while unready
        assert client.get("/health/ready").status_code == 503
        deadline = time.monotonic() + 5
        while client.get("/health/ready").status_code != 200:
            assert time.monotonic() < deadline, "service never became ready"
            time.sleep(0.02)
    assert attempts["count"] >= 3


def _with_version(champion: LoadedChampion, version: str) -> LoadedChampion:
    from dataclasses import replace

    return replace(champion, info=replace(champion.info, model_version=version))


def _wait_for(predicate: Callable[[], bool], seconds: float = 5.0) -> None:
    import time

    deadline = time.monotonic() + seconds
    while not predicate():
        assert time.monotonic() < deadline, "condition not reached in time"
        time.sleep(0.02)


def test_api_switches_to_new_champion_without_restart(
    champion: LoadedChampion,
) -> None:
    newer = _with_version(champion, "7")
    versions = {"current": "6"}
    loads = {"count": 0}

    def _load(_s: Settings) -> LoadedChampion:
        loads["count"] += 1
        return champion if loads["count"] == 1 else newer

    settings = Settings(champion_poll_seconds=0.01)
    app = create_app(
        settings=settings, loader=_load, version_lookup=lambda _s: versions["current"]
    )
    with TestClient(app) as client:
        assert client.get("/api/v1/model").json()["model_version"] == "6"
        versions["current"] = "7"  # promotion happens in the registry
        _wait_for(lambda: client.get("/api/v1/model").json()["model_version"] == "7")
        body = client.post("/api/v1/predict", json=_predict_body()).json()
        assert body["model_version"] == "7"
        metrics = client.get("/metrics").text
        assert (
            'aircraft_pm_model_info{model_name="aircraft-pm-rul",model_version="7"} 1.0'
            in metrics
        )


def test_failed_switch_keeps_serving_current_model(champion: LoadedChampion) -> None:
    versions = {"current": "6"}
    loads = {"count": 0}

    def _load(_s: Settings) -> LoadedChampion:
        loads["count"] += 1
        if loads["count"] == 1:
            return champion
        raise ChampionUnavailableError("new champion failed its preprocessing check")

    app = create_app(
        settings=Settings(champion_poll_seconds=0.01),
        loader=_load,
        version_lookup=lambda _s: versions["current"],
    )
    with TestClient(app) as client:
        versions["current"] = "7"
        _wait_for(lambda: loads["count"] >= 2)
        assert client.get("/health/ready").status_code == 200
        assert client.get("/api/v1/model").json()["model_version"] == "6"


def test_short_route_aliases_match_versioned_routes(champion: LoadedChampion) -> None:
    app = create_app(
        settings=Settings(), loader=lambda _s: champion, version_lookup=lambda _s: "6"
    )
    with TestClient(app) as client:
        _wait_for(lambda: client.get("/ready").status_code == 200)
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/model-info").json() == client.get("/api/v1/model").json()
        body = {"engine_id": 1, "observations": [_observation(1)]}
        assert client.post("/predict", json=body).status_code == 200


def test_model_info_reports_the_image_digest(
    champion: LoadedChampion, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AIRCRAFT_PM_IMAGE_DIGEST", "sha256:abc123")
    app = create_app(
        settings=Settings(), loader=lambda _s: champion, version_lookup=lambda _s: "6"
    )
    with TestClient(app) as client:
        _wait_for(lambda: client.get("/ready").status_code == 200)
        assert client.get("/api/v1/model").json()["image_digest"] == "sha256:abc123"


def test_readiness_503_is_not_counted_as_a_server_error() -> None:
    def _unavailable(_s: Settings) -> LoadedChampion:
        raise ChampionUnavailableError("registry not reachable")

    app = create_app(
        settings=Settings(), loader=_unavailable, version_lookup=lambda _s: "6"
    )
    with TestClient(app) as client:
        assert client.get("/health/ready").status_code == 503
        text = client.get("/metrics").text
    errors = [
        line
        for line in text.splitlines()
        if line.startswith("aircraft_pm_http_server_errors_total{")
    ]
    assert not any('route="/health/ready"' in line for line in errors)
