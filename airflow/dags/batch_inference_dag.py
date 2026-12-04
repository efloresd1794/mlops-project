"""batch_inference: score the latest observation of each engine with the champion.

Requires a champion alias. Output is idempotent per run: a retry rewrites the same
folder, data/predictions/<date>/<run_id>/. On success it triggers monitoring.
"""

from __future__ import annotations

from datetime import datetime

from _common import DEFAULT_ARGS, START_DATE_DEFAULT, safe_id
from airflow.providers.standard.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.sdk import dag, task


@dag(
    dag_id="batch_inference",
    description=(
        "Score latest engine observations with the champion; idempotent output."
    ),
    schedule=None,
    start_date=datetime.fromisoformat(START_DATE_DEFAULT),
    catchup=False,
    default_args=DEFAULT_ARGS,
    max_active_runs=1,
    tags=["aircraft-pm", "inference"],
)
def batch_inference() -> None:
    @task
    def score() -> dict[str, object]:
        from airflow.sdk import get_current_context

        from aircraft_pm.config.settings import Settings
        from aircraft_pm.pipeline.batch import score_champion

        context = get_current_context()
        # Airflow 3 removed `ds` from the context; run_after is set for manual runs too.
        batch_date = context["dag_run"].run_after.date().isoformat()
        batch_run_id = safe_id(str(context["run_id"]))
        result = score_champion(
            Settings(), batch_date=batch_date, batch_run_id=batch_run_id
        )
        print(
            f"scored {result.rows} engines with model v{result.model_version}; "
            f"output={result.output_dir} skipped_existing={result.skipped}"
        )
        return {"output_dir": str(result.output_dir), "rows": result.rows}

    done = score()
    trigger = TriggerDagRunOperator(
        task_id="trigger_monitoring",
        trigger_dag_id="monitoring",
        conf={"batch_dir": "{{ ti.xcom_pull(task_ids='score')['output_dir'] }}"},
        wait_for_completion=True,
        poke_interval=15,
        reset_dag_run=True,
    )
    done >> trigger


batch_inference()
