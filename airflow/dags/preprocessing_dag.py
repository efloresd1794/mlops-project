"""preprocessing: validate, build features and splits, check quality, persist outputs.

Triggered by data_ingestion. Triggers training on success.
"""

from __future__ import annotations

from datetime import datetime

from _common import DEFAULT_ARGS, START_DATE_DEFAULT
from airflow.providers.standard.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.sdk import dag, task


@dag(
    dag_id="preprocessing",
    description=(
        "Validate raw data and persist features, splits, and reference statistics."
    ),
    schedule=None,
    start_date=datetime.fromisoformat(START_DATE_DEFAULT),
    catchup=False,
    default_args=DEFAULT_ARGS,
    tags=["aircraft-pm", "data"],
)
def preprocessing() -> None:
    @task
    def run_preprocessing() -> dict[str, object]:
        from pathlib import Path

        from aircraft_pm.config.settings import Settings
        from aircraft_pm.pipeline.preprocessing import run_preprocessing as run

        settings = Settings()
        result = run(Path(settings.data_dir), seed=settings.seed)
        print(
            f"dataset_version={result.dataset_version} "
            f"features={result.n_features} "
            f"dropped={list(result.dropped_constant_sensors)}"
        )
        return {
            "dataset_version": result.dataset_version,
            "preprocessing_sha256": result.preprocessing_sha256,
        }

    done = run_preprocessing()
    trigger = TriggerDagRunOperator(
        task_id="trigger_training",
        trigger_dag_id="training",
        wait_for_completion=True,
        poke_interval=15,
        reset_dag_run=True,
    )
    done >> trigger


preprocessing()
