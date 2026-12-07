"""Retraining requests: drift alerts open a review request, a person approves it.

Flow
1. The monitoring run records alerts. If there are any, it opens a request in
   `reports/generated/retraining/<batch_run_id>.json` with status `pending_review`.
   Nothing is retrained at this point.
2. A reviewer approves or rejects the request (`approve` / `reject`).
3. Only an approved request can start training (`trigger`). The request then
   becomes `triggered`.
4. Training still ends in the quality gates and the manual promotion DAG. Approval
   starts the run. It never promotes a model by itself.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from aircraft_pm.common.fileio import atomic_write_text

PENDING = "pending_review"
APPROVED = "approved"
REJECTED = "rejected"
TRIGGERED = "triggered"
REQUEST_DIR = Path("generated") / "retraining"
TRAINING_ENTRY_DAG = "data_ingestion"  # chains to preprocessing and training


@dataclass
class RetrainingRequest:
    batch_run_id: str
    status: str
    reasons: list[str]
    monitoring_report: str
    created_utc: str
    decision: dict[str, str] = field(default_factory=dict)
    triggered_utc: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def request_path(reports_dir: Path, batch_run_id: str) -> Path:
    return reports_dir / REQUEST_DIR / f"{batch_run_id}.json"


def load_request(path: Path) -> RetrainingRequest:
    return RetrainingRequest(**json.loads(path.read_text(encoding="utf-8")))


def _save(path: Path, request: RetrainingRequest) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps(request.to_dict(), indent=2) + "\n")


def open_request(
    reports_dir: Path,
    batch_run_id: str,
    alerts: list[str],
    monitoring_report: Path,
) -> Path | None:
    """Open a review request if there are alerts. Returns its path, or None.

    An existing request for the same batch is kept as it is, so a rerun of
    monitoring cannot reset a decision that was already made.
    """
    if not alerts:
        return None
    path = request_path(reports_dir, batch_run_id)
    if path.exists():
        return path
    _save(
        path,
        RetrainingRequest(
            batch_run_id=batch_run_id,
            status=PENDING,
            reasons=list(alerts),
            monitoring_report=str(monitoring_report),
            created_utc=_now(),
        ),
    )
    return path


def decide(
    path: Path, approve: bool, reviewer: str, note: str = ""
) -> RetrainingRequest:
    request = load_request(path)
    if request.status != PENDING:
        raise ValueError(
            f"request is '{request.status}', only '{PENDING}' can be decided"
        )
    if not reviewer.strip():
        raise ValueError("a reviewer name is required")
    request.status = APPROVED if approve else REJECTED
    request.decision = {
        "reviewer": reviewer.strip(),
        "decided_utc": _now(),
        "note": note,
    }
    _save(path, request)
    return request


def mark_triggered(path: Path) -> RetrainingRequest:
    request = load_request(path)
    if request.status != APPROVED:
        raise ValueError(
            f"request is '{request.status}'; only an approved request can train"
        )
    request.status = TRIGGERED
    request.triggered_utc = _now()
    _save(path, request)
    return request


def trigger_training(path: Path) -> int:
    """Start the training chain through the running Airflow scheduler."""
    request = load_request(path)
    if request.status != APPROVED:
        print(f"refusing: request status is '{request.status}', not 'approved'")
        return 1
    command = [
        "docker",
        "compose",
        "exec",
        "airflow-scheduler",
        "airflow",
        "dags",
        "trigger",
        TRAINING_ENTRY_DAG,
    ]
    result = subprocess.run(command, check=False)
    if result.returncode != 0:
        print("trigger failed; the request stays approved")
        return result.returncode
    mark_triggered(path)
    print(f"training chain started from {TRAINING_ENTRY_DAG}; request marked triggered")
    return 0


def _list(reports_dir: Path) -> int:
    root = reports_dir / REQUEST_DIR
    paths = sorted(root.glob("*.json")) if root.exists() else []
    if not paths:
        print("no retraining requests")
        return 0
    for path in paths:
        r = load_request(path)
        who = r.decision.get("reviewer", "-")
        print(f"{r.batch_run_id:<40} {r.status:<15} reviewer={who}  {path}")
        for reason in r.reasons:
            print(f"    - {reason}")
    return 0


def main(argv: list[str] | None = None) -> int:
    from aircraft_pm.config.settings import Settings

    parser = argparse.ArgumentParser(prog="aircraft_pm.pipeline.retraining")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list")
    for name in ("approve", "reject"):
        p = sub.add_parser(name)
        p.add_argument("request", type=Path)
        p.add_argument("--reviewer", required=True)
        p.add_argument("--note", default="")
    trig = sub.add_parser("trigger")
    trig.add_argument("request", type=Path)
    args = parser.parse_args(argv)
    reports_dir = Path(Settings().reports_dir)

    if args.command == "list":
        return _list(reports_dir)
    if args.command in ("approve", "reject"):
        request = decide(
            args.request,
            approve=args.command == "approve",
            reviewer=args.reviewer,
            note=args.note,
        )
        print(f"request {request.batch_run_id} is now '{request.status}'")
        return 0
    return trigger_training(args.request)


if __name__ == "__main__":
    sys.exit(main())
