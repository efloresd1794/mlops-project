"""data_ingestion: obtain, verify, extract, and validate the C-MAPSS dataset.

Schedule: manual trigger (simulated data does not change). On success it
triggers preprocessing.
"""

from __future__ import annotations

from datetime import datetime

from _common import DEFAULT_ARGS, START_DATE_DEFAULT
from airflow.providers.standard.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.sdk import Param, dag, task


@dag(
    dag_id="data_ingestion",
    description="Download (if needed), verify, extract, and validate C-MAPSS FD001.",
    schedule=None,
    start_date=datetime.fromisoformat(START_DATE_DEFAULT),
    catchup=False,
    default_args=DEFAULT_ARGS,
    params={"force_download": Param(False, type="boolean")},
    tags=["aircraft-pm", "data"],
)
def data_ingestion() -> None:
    @task
    def check_present() -> bool:
        from pathlib import Path

        from aircraft_pm.config.settings import Settings
        from aircraft_pm.pipeline.ingestion import is_present

        present = is_present(Path(Settings().data_dir))
        print(f"dataset already present: {present}")
        return present

    @task
    def download_verify_extract(present: bool) -> dict[str, object]:
        from pathlib import Path

        from airflow.sdk import get_current_context

        from aircraft_pm.config.settings import Settings
        from aircraft_pm.pipeline.ingestion import ingest

        force = bool(get_current_context()["params"]["force_download"])
        result = ingest(Path(Settings().data_dir), force=force or not present)
        print(f"downloaded={result.downloaded} archive_sha256={result.archive_sha256}")
        return {
            "downloaded": result.downloaded,
            "archive_sha256": result.archive_sha256,
            "n_files": len(result.extracted_files),
        }

    @task
    def validate_inventory(summary: dict[str, object]) -> dict[str, object]:
        from pathlib import Path

        from aircraft_pm.config.settings import Settings
        from aircraft_pm.data.validation import validate_subset
        from aircraft_pm.pipeline.ingestion import extract_dir

        report = validate_subset(extract_dir(Path(Settings().data_dir)), "FD001")
        if not report.passed:
            raise ValueError("FD001 validation failed: " + "; ".join(report.failures))
        print("FD001 inventory and schema validated")
        return summary

    @task
    def mark_available(summary: dict[str, object]) -> str:
        from pathlib import Path

        from aircraft_pm.config.settings import Settings
        from aircraft_pm.pipeline.ingestion import manifest_path

        manifest = manifest_path(Path(Settings().data_dir))
        if not manifest.is_file():
            raise FileNotFoundError(f"manifest missing: {manifest}")
        version = f"cmapss-fd001-{summary['archive_sha256']!s:.12}"
        print(f"dataset available: {version}")
        return version

    present = check_present()
    summary = download_verify_extract(present)
    checked = validate_inventory(summary)
    available = mark_available(checked)
    trigger = TriggerDagRunOperator(
        task_id="trigger_preprocessing",
        trigger_dag_id="preprocessing",
        wait_for_completion=True,
        poke_interval=15,
        reset_dag_run=True,
    )
    available >> trigger


data_ingestion()
