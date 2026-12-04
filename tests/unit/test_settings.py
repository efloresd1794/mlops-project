from __future__ import annotations

import pytest

from aircraft_pm.config.settings import Settings


def test_defaults_are_local_and_fd001(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("AIRCRAFT_PM_ENV", "AIRCRAFT_PM_SEED", "AIRCRAFT_PM_DATA_SUBSET"):
        monkeypatch.delenv(key, raising=False)
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.env == "local"
    assert settings.seed == 42
    assert settings.data_subset == "FD001"


def test_environment_overrides_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AIRCRAFT_PM_DATA_SUBSET", "FD003")
    monkeypatch.setenv("AIRCRAFT_PM_SEED", "7")
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.data_subset == "FD003"
    assert settings.seed == 7


def test_invalid_subset_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AIRCRAFT_PM_DATA_SUBSET", "FD999")
    with pytest.raises(ValueError):
        Settings(_env_file=None)  # type: ignore[call-arg]
