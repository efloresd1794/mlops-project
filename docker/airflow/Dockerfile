# Airflow 3.4.0 (Python 3.12) plus the project's pinned runtime dependencies.
# requirements.lock.txt is resolved from requirements.in with the committed
# Airflow constraints (constraints-3.4.0-py3.12.txt). The project source is
# bind-mounted, so code changes do not need a rebuild.
FROM apache/airflow:3.4.0-python3.12

COPY --chown=airflow:root requirements.lock.txt constraints-3.4.0-py3.12.txt /tmp/build/

RUN pip install --no-cache-dir \
      -r /tmp/build/requirements.lock.txt \
      --constraint /tmp/build/constraints-3.4.0-py3.12.txt \
    && pip check
