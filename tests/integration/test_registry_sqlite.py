"""Alias and rollback behaviour against a real MLflow store (SQLite, no Docker)."""

from __future__ import annotations

from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pytest
from mlflow import MlflowClient
from sklearn.dummy import DummyRegressor

from aircraft_pm.config.settings import Settings
from aircraft_pm.models.promote import rollback


@pytest.fixture()
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("AIRCRAFT_PM_REGISTERED_MODEL_NAME", "test-rul")
    mlflow.set_tracking_uri(uri)
    # MLflow writes some logged-model files under ./mlruns, relative to the working
    # directory. Run the test from tmp_path so nothing lands in the repository.
    monkeypatch.chdir(tmp_path)
    return Settings(_env_file=None)  # type: ignore[call-arg]


def _register(settings: Settings, approved: bool) -> str:
    model = DummyRegressor(strategy="constant", constant=1.0).fit(
        np.zeros((2, 1)), [1.0, 1.0]
    )
    with mlflow.start_run() as run:
        info = mlflow.sklearn.log_model(model, name="model")
    mv = mlflow.register_model(info.model_uri, settings.registered_model_name)
    client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
    client.set_model_version_tag(
        settings.registered_model_name,
        mv.version,
        "validation_status",
        "approved" if approved else "rejected",
    )
    assert run.info.run_id
    return str(mv.version)


def test_rollback_refuses_versions_never_approved(
    settings: Settings, tmp_path: Path
) -> None:
    rejected = _register(settings, approved=False)
    with pytest.raises(ValueError, match="not 'approved'"):
        rollback(settings, rejected, log_path=tmp_path / "log.jsonl")


def test_rollback_moves_alias_to_approved_version_and_logs(
    settings: Settings, tmp_path: Path
) -> None:
    v1 = _register(settings, approved=True)
    v2 = _register(settings, approved=True)
    client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
    client.set_registered_model_alias(settings.registered_model_name, "champion", v2)

    previous = rollback(settings, v1, log_path=tmp_path / "log.jsonl")

    assert previous == v2
    alias = client.get_model_version_by_alias(
        settings.registered_model_name, "champion"
    )
    assert str(alias.version) == v1
    log = (tmp_path / "log.jsonl").read_text(encoding="utf-8")
    assert '"action": "rollback"' in log
