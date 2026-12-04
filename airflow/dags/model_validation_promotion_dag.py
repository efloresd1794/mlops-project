"""model_validation_promotion: run quality gates and promote candidates that pass.

Rejected candidates are recorded and leave the champion unchanged. A rejection is
a valid outcome, so the run succeeds and the reasons are logged. Runs manually
or from training, with conf {"versions": "3,4"}.
"""

from __future__ import annotations

from datetime import datetime

from _common import DEFAULT_ARGS, GATES_PATH, START_DATE_DEFAULT
from airflow.sdk import Param, dag, task


@dag(
    dag_id="model_validation_promotion",
    description=(
        "Validate candidate versions against quality gates; promote passing ones."
    ),
    schedule=None,
    start_date=datetime.fromisoformat(START_DATE_DEFAULT),
    catchup=False,
    default_args=DEFAULT_ARGS,
    params={
        "versions": Param("", type="string", description="Comma-separated versions")
    },
    tags=["aircraft-pm", "registry"],
)
def model_validation_promotion() -> None:
    @task
    def validate_and_promote() -> list[dict[str, object]]:
        from pathlib import Path

        from airflow.sdk import get_current_context

        from aircraft_pm.config.settings import Settings
        from aircraft_pm.pipeline.validation import validate_and_promote as run

        raw = str(get_current_context()["params"]["versions"]).strip()
        versions = [v.strip() for v in raw.split(",") if v.strip()]
        if not versions:
            raise ValueError("no candidate versions given in conf 'versions'")
        outcomes = run(Settings(), versions, Path(GATES_PATH))
        for outcome in outcomes:
            verdict = "PROMOTED" if outcome["promoted"] else "REJECTED"
            print(
                f"{verdict} v{outcome['candidate_version']}: champion "
                f"{outcome['champion_before']} -> {outcome['champion_after']}"
            )
            for reason in outcome["failure_reasons"]:  # type: ignore[attr-defined]
                print(f"  - {reason}")
        return outcomes

    validate_and_promote()


model_validation_promotion()
