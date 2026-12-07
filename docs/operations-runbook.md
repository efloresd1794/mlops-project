# Operations runbook (local Docker Compose)

How I run this project on my own machine. There is no production deployment, and
nothing here should be read as one.

## Before you start

- Docker Desktop with **at least 8 GB** of memory. With 4 GB, the API server and
  MLflow get OOM-killed (exit 137) during Airflow training runs.
- `.env` exists, created from `.env.example`. It must set `AIRFLOW_FERNET_KEY`,
  `AIRFLOW_JWT_SECRET`, `GRAFANA_ADMIN_PASSWORD`, and the database passwords.
  Compose refuses to start Grafana without `GRAFANA_ADMIN_PASSWORD`.
- The project lives on an external drive, so macOS writes `._*` files into it.
  `make up` and `make api` run `dot_clean .` first. If a build still fails with
  `._*` or xattr errors, run `dot_clean .` by hand and try again.
- Use the Make targets rather than `docker compose up` or `uv run` directly. The
  Makefile sets the virtualenv path, and it passes the image ID and the Git commit
  into the containers. Without them, the API reports `unknown` as its image, and
  Airflow runs record `unversioned` as their code revision.

## Startup

```bash
make setup          # local virtualenv from uv.lock
make data-download  # one time: fetch and verify the archive (about 12 MB)
make train-baseline # optional, one time: preprocessing and the baseline report
make up             # build and start all services in the background
make airflow        # prints the Airflow UI address
make mlflow         # prints the MLflow UI address
make api            # rebuilds and restarts the prediction API
make monitoring     # prints Prometheus and Grafana addresses
docker compose ps   # every service should be Up, and healthy where marked
```

Airflow login is `admin`. The generated password is in
`/opt/airflow/simple_auth_manager_passwords.json.generated` inside the
`airflow-api-server` container. This is for local development only.

If `docker compose ps` shows services as `exited`, nothing is running. Start them
with `make up`. If they exit straight away, check `docker compose logs <service>`.

## Health checks

| Check | Expected |
|---|---|
| `curl -s http://127.0.0.1:8000/health/live` | `{"status":"ok"}`. `/health` is an alias |
| `curl -s http://127.0.0.1:8000/health/ready` | `{"status":"ready","model_version":"<n>"}`. 503 means no champion is loaded. `/ready` is an alias |
| `curl -s http://127.0.0.1:8000/api/v1/model` | Model name, version, alias, training run ID, preprocessing hash, and `image_digest`. `/model-info` is an alias |
| `http://127.0.0.1:9090/targets` | `aircraft-pm-api` and `prometheus` are `UP` |
| `http://127.0.0.1:9090/alerts` | No alert firing in normal operation |
| `docker compose exec airflow-scheduler airflow dags list-import-errors` | `No data found` |

## Running the pipeline

Trigger `data_ingestion`. The chain then runs preprocessing, training, and
`model_validation_promotion`. Promotion moves the `champion` alias only if the
candidate passes the quality gates.

```bash
docker compose exec airflow-scheduler airflow dags trigger data_ingestion
docker compose exec airflow-scheduler airflow dags trigger batch_inference
```

`batch_inference` scores the test engines with the current champion, and then it
triggers `monitoring`. Check run states in the Airflow UI, or in the metadata
database:

```bash
docker compose exec postgres sh -c 'psql -U "$AIRFLOW_DB_USER" -d airflow \
  -c "select dag_id, state, queued_at from dag_run order by queued_at desc limit 8;"'
```

Outputs to inspect:

- `reports/generated/promotion_log.jsonl`: one line per promotion decision.
- `reports/generated/validation/aircraft-pm-rul-v<n>.json`: gate evidence for each candidate.
- `data/predictions/<date>/<run_id>/predictions.csv` and `metadata.json`. The
  `status: complete` marker is written last.
- `reports/generated/monitoring/<run_id>.json`: data quality, input drift, and
  prediction drift. `notes` explains any reference reset.
- `reports/generated/retraining/<run_id>.json`: present only when monitoring raised
  an alert. See the next section.

## Rollback

Rollback points the `champion` alias back at a version that passed its gates:

```bash
make registry-status                 # current champion and version statuses
make rollback VERSION=6              # must be a previously approved version
```

The API picks up the change on its next poll (`AIRCRAFT_PM_CHAMPION_POLL_SECONDS`,
default 30 s). Confirm with `curl -s http://127.0.0.1:8000/api/v1/model`, and
check `aircraft_pm_champion_switches_total` in Prometheus.

A rejected candidate never changes the alias. Promotion requires passing the
gates. You cannot promote a candidate directly to `champion`.

## Retraining requests

Drift does not retrain anything by itself. When the monitoring run raises an
alert, it writes a request to `reports/generated/retraining/<batch_run_id>.json`
with status `pending_review`. A reviewer then decides on it:

```bash
make retraining-requests                                   # list requests and their status
make retrain-approve REQUEST=<file> REVIEWER=ana NOTE="drift confirmed"
make retrain-reject  REQUEST=<file> REVIEWER=ana NOTE="seasonal, not a fault"
make retrain         REQUEST=<file>                        # approved requests only
```

`make retrain` starts the training chain from `data_ingestion`, and the request
becomes `triggered`. Approval starts training and nothing more. The chain then
promotes the candidate only if it passes the quality gates. No reviewer signs off
on promotion. A rerun of monitoring never changes a decision that was already
made.

## Model comparison and cost reports

```bash
make train-baseline        # FD001 baseline (preprocessing, then training)
make compare-models        # naive, HGB, Random Forest, LightGBM (comparison only)
make capped-experiment     # capped RUL target (CAP=125 by default)
make benchmark             # training time, model size, latency, throughput
make drift-scenario        # synthetic drift, labeled as synthetic
```

These write to `reports/generated/` and do not change the registry.

## Troubleshooting

| Symptom | Likely cause | Action |
|---|---|---|
| Airflow tasks fail with `Connection refused` to the execution API; containers show exit 137 | Docker memory too low; the API server was OOM-killed | Raise Docker Desktop memory to 8 GB, then `make up` |
| `preprocessing` or `training` killed with SIGKILL | Out of memory | Same as above |
| `/health/ready` returns 503 | No champion, MLflow unreachable, or the artifact hash does not match | Check `docker compose logs api`. The service retries every 15 s and recovers once MLflow returns. Expected during an MLflow outage |
| `AircraftPmModelNotReady` firing | Same as above, held for 1 min | Same as above |
| `AircraftPmServerErrors` firing | Real 5xx responses in the last 5 min. Readiness 503s do not count | Check `docker compose logs api` for tracebacks |
| Host requests to `localhost:5000` get 403 | macOS AirPlay Receiver uses port 5000, or the MLflow host check | Use `127.0.0.1`, or turn off AirPlay Receiver |
| Docker build fails with `._*` or xattr errors | macOS metadata on the external drive | `dot_clean .`, then `make api` |
| `docker compose config` fails on Grafana | `GRAFANA_ADMIN_PASSWORD`, `AIRFLOW_DB_USER`, or `AIRFLOW_DB_PASSWORD` unset | Set them in `.env` |
| `batch_inference` fails on the `score` task | No champion, or preprocessing hash mismatch | Run `make registry-status`, then re-run `training` |
| `image_digest` reads `unknown` in `/api/v1/model` | The API was started with `docker compose up` directly | Use `make api` |
| Candidate metadata says `unversioned (no git repository)` | The stack was started before the commit was passed in, or outside `make` | Restart with `make up`. Older candidates stay unversioned |
| `make retrain` refuses with `status is 'pending_review'` | The request has not been approved | Run `make retrain-approve` first, or `make retrain-reject` |
| Prometheus target `DOWN` right after `docker compose restart api` | Scrape during restart | Wait one scrape interval (15 s) |
| Monitoring report says `champion changed` | The prediction reference was reset for the new version | Expected. The next batch is compared with this one |

## Synthetic drift experiment

```bash
make drift-scenario
```

This writes `data/synthetic/drift/test_FD001_drifted.txt` and
`reports/generated/drift/synthetic_drift_scenario.json`. The original test file is
never changed. The JSON carries `"synthetic": true`. The scenario checks the
detection path only. It does not open retraining requests, because it does not run
the monitoring DAG. It is not a measurement of real drift.

## Cleanup

| Command | Effect | Data kept |
|---|---|---|
| `make down` | Stops all containers | Yes: volumes stay |
| `make clean` | Removes Python caches and build output | Yes: `data/` is never touched |
| `docker compose down -v` | **Destructive.** Deletes the volumes: MLflow artifacts, the Postgres databases (MLflow registry and Airflow metadata), Prometheus and Grafana data, and Airflow logs | No |

`make down` never deletes volumes. There is no Makefile target for the
destructive command on purpose. Run it by hand, and only when you want to discard
the registry and all run history. Dataset files in `data/` are not touched by
`docker compose down -v`. Delete `data/` yourself if you want those gone too.

After a `down -v`, the MLflow registry is empty. Run `make train-baseline`, then
`make register-candidate KIND=hgb`, and promote again before the API can start.
