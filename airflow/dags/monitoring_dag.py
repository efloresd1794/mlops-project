"""monitoring: input drift, prediction drift, and data quality for a scored batch.

Takes conf {"batch_dir": "..."}, or the most recent complete batch when empty. Alerts
are logged as warnings and recorded in the report. They do not fail the run.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from _common import DEFAULT_ARGS, START_DATE_DEFAULT
from airflow.sdk import Param, dag, task


@dag(
    dag_id="monitoring",
    description="Input drift, prediction drift, and data quality for a scored batch.",
    schedule=None,
    start_date=datetime.fromisoformat(START_DATE_DEFAULT),
    catchup=False,
    default_args=DEFAULT_ARGS,
    params={
        "batch_dir": Param("", type="string", description="Batch folder (optional)")
    },
    tags=["aircraft-pm", "monitoring"],
)
def monitoring() -> None:
    @task
    def find_batch() -> str:
        from airflow.sdk import get_current_context

        from aircraft_pm.config.settings import Settings
        from aircraft_pm.pipeline.batch import METADATA_NAME

        given = str(get_current_context()["params"]["batch_dir"]).strip()
        if given:
            return given
        root = Path(Settings().data_dir) / "predictions"
        candidates = sorted(root.glob(f"*/*/{METADATA_NAME}"))
        if not candidates:
            raise FileNotFoundError("no scored batch found; run batch_inference first")
        return str(candidates[-1].parent)

    @task
    def run_monitoring(batch_dir: str) -> dict[str, object]:
        from pathlib import Path as _Path

        from aircraft_pm.config.settings import Settings
        from aircraft_pm.pipeline.monitoring import run_monitoring as run

        report = run(Settings(), _Path(batch_dir))
        print(
            f"monitoring report for {report.batch_run_id}: "
            f"{len(report.alerts)} alert(s)"
        )
        for alert in report.alerts:
            print(f"ALERT: {alert}")
        return {"batch_run_id": report.batch_run_id, "alerts": report.alerts}

    run_monitoring(find_batch())


monitoring()
