"""Source revision helper: a short Git SHA, or a fixed marker outside a checkout."""

from __future__ import annotations

import subprocess

import pytest

from aircraft_pm.common import revision


def test_revision_is_a_short_sha_inside_this_checkout() -> None:
    revision.code_revision.cache_clear()
    value = revision.code_revision()
    assert value == revision.UNVERSIONED or value.split("+")[0].isalnum()


def test_injected_revision_wins_over_git(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AIRCRAFT_PM_CODE_REVISION", "abc123def456+dirty")
    revision.code_revision.cache_clear()
    assert revision.code_revision() == "abc123def456+dirty"
    revision.code_revision.cache_clear()


def test_revision_falls_back_when_git_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _no_git(*_args: str) -> str:
        raise subprocess.CalledProcessError(128, "git")

    monkeypatch.delenv("AIRCRAFT_PM_CODE_REVISION", raising=False)
    monkeypatch.setattr(revision, "_git", _no_git)
    revision.code_revision.cache_clear()
    assert revision.code_revision() == revision.UNVERSIONED
    revision.code_revision.cache_clear()


def test_dirty_suffix_is_added_when_tracked_files_changed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fake_git(*args: str) -> str:
        return "abc123def456" if args[0] == "rev-parse" else " M src/x.py"

    monkeypatch.delenv("AIRCRAFT_PM_CODE_REVISION", raising=False)
    monkeypatch.setattr(revision, "_git", _fake_git)
    revision.code_revision.cache_clear()
    assert revision.code_revision() == "abc123def456+dirty"
    revision.code_revision.cache_clear()
