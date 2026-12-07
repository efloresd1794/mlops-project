"""Retraining requests: drift opens a review request, only approval starts training."""

from __future__ import annotations

from pathlib import Path

import pytest

from aircraft_pm.pipeline import retraining as rt


def test_no_alerts_opens_no_request(tmp_path: Path) -> None:
    assert rt.open_request(tmp_path, "b1", [], tmp_path / "m.json") is None
    assert not (tmp_path / rt.REQUEST_DIR).exists()


def test_alerts_open_a_pending_request_that_is_not_retrained(tmp_path: Path) -> None:
    path = rt.open_request(tmp_path, "b1", ["mean shift"], tmp_path / "m.json")
    assert path is not None
    request = rt.load_request(path)
    assert request.status == rt.PENDING
    assert request.reasons == ["mean shift"]
    with pytest.raises(ValueError, match="only an approved request"):
        rt.mark_triggered(path)


def test_rerun_does_not_reset_a_decision(tmp_path: Path) -> None:
    path = rt.open_request(tmp_path, "b1", ["x"], tmp_path / "m.json")
    assert path is not None
    rt.decide(path, approve=False, reviewer="ana")
    again = rt.open_request(tmp_path, "b1", ["x"], tmp_path / "m.json")
    assert again == path
    assert rt.load_request(path).status == rt.REJECTED


def test_approved_request_can_be_triggered_once(tmp_path: Path) -> None:
    path = rt.open_request(tmp_path, "b1", ["x"], tmp_path / "m.json")
    assert path is not None
    approved = rt.decide(path, approve=True, reviewer="ana", note="drift confirmed")
    assert approved.decision["reviewer"] == "ana"
    assert rt.mark_triggered(path).status == rt.TRIGGERED
    with pytest.raises(ValueError):
        rt.mark_triggered(path)


def test_decision_requires_a_reviewer_and_a_pending_request(tmp_path: Path) -> None:
    path = rt.open_request(tmp_path, "b1", ["x"], tmp_path / "m.json")
    assert path is not None
    with pytest.raises(ValueError, match="reviewer"):
        rt.decide(path, approve=True, reviewer="  ")
    rt.decide(path, approve=True, reviewer="ana")
    with pytest.raises(ValueError, match="only 'pending_review'"):
        rt.decide(path, approve=False, reviewer="bob")
