"""training: train baseline and HistGradientBoosting candidates and register them.

Triggered by preprocessing. Triggers model validation with the registered versions.
"""

from __future__ import annotations

from datetime import datetime

from _common import DEFAULT_ARGS, START_DATE_DEFAULT
from airflow.providers.standard.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.sdk import dag, task

CANDIDATE_KINDS = ("naive", "hgb")


@dag(
    dag_id="training",
    description=(
        "Train naive baseline and HGB candidates; log to MLflow; register versions."
    ),
    schedule=None,
    start_date=datetime.fromisoformat(START_DATE_DEFAULT),
    catchup=False,
    default_args=DEFAULT_ARGS,
    tags=["aircraft-pm", "training"],
)
def training() -> None:
    @task
    def train_candidates() -> dict[str, str]:
        from aircraft_pm.config.settings import Settings
        from aircraft_pm.pipeline.training import train_candidates as train

        settings = Settings()
        outcome = train(settings, seed=settings.seed, kinds=CANDIDATE_KINDS)
        print(
            f"dataset_version={outcome.dataset_version} candidates={outcome.candidates}"
        )
        return {
            "versions_csv": ",".join(outcome.candidates[k] for k in CANDIDATE_KINDS),
            **{f"version_{k}": v for k, v in outcome.candidates.items()},
        }

    registered = train_candidates()
    trigger = TriggerDagRunOperator(
        task_id="trigger_validation",
        trigger_dag_id="model_validation_promotion",
        conf={
            "versions": (
                "{{ ti.xcom_pull(task_ids='train_candidates')['versions_csv'] }}"
            )
        },
        wait_for_completion=True,
        poke_interval=15,
        reset_dag_run=True,
    )
    registered >> trigger


training()
