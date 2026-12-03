# API

Running, configuring, securing and deploying the prediction service.

## Running the API

Linux / macOS:

```bash
export ML_RUN_DIR=artifacts/runs/<run>
export ML_TRACE_DB=$PWD/artifacts/traces/predictions.db
export ML_PREDICT_KEY=<random-key>
export ML_TRACE_READ_KEY=<another-random-key>
python -m uvicorn fastapi_boilerplate.app.main:create_app --factory --port 8000
```

Windows PowerShell:

```powershell
$env:ML_RUN_DIR = "artifacts/runs/<run>"
$env:ML_TRACE_DB = "$PWD/artifacts/traces/predictions.db"
$env:ML_PREDICT_KEY = "<random-key>"
$env:ML_TRACE_READ_KEY = "<another-random-key>"
python -m uvicorn fastapi_boilerplate.app.main:create_app --factory --port 8000
```

### Request format

For a schema-bound model, records use the schema's feature names and raw category
values; unknown categories, out-of-range numbers and missing or extra fields
(including sensitive columns) return 422:

```json
{"records": [{"age": 39, "workclass": "State-gov", "fnlwgt": 77516,
  "education": "Bachelors", "education_num": 13, "marital_status": "Never-married",
  "occupation": "Adm-clerical", "relationship": "Not-in-family", "capital_gain": 2174,
  "capital_loss": 0, "hours_per_week": 40, "native_country": "United-States"}]}
```

`/what-if` takes `{"record": {...}, "feature": "education", "values": ["Masters"]}`.
`GET /model/schema` lists the accepted fields (type, range, categories,
whether `null` is accepted). OpenAPI (`/docs`) shows both request body shapes
for `/predict`, `/what-if` and `/explain`; validation still follows the loaded
model, with the same 422 errors and the 1 MB body limit.

**Missing values.** Runs trained with the current version store a training-time
imputation record (see [data](data.md#missing-values-and-imputation)). For them a
feature may be sent as `null`: it is replaced by the train median (numerical) or
the unknown/most frequent category (categorical), the same way in `/predict`,
`/what-if` and `/explain`. The response lists the imputed feature names
(`imputed_features`), and a record with more than `ML_IMPUTATION_MAX_RELIABLE`
(default 0) imputed features is downgraded from `reliable` to `uncertain`. Older
runs keep rejecting `null` with 422; an absent field is always 422.
Models trained on synthetic data keep the `feature_1` / `feature_2` / `category_id`
format.

## Life of a prediction request

1. The request body size is checked and the API key and rate limit are enforced.
2. The input is validated against the model's input contract.
3. The model returns a probability, which is calibrated if a calibration bundle is loaded.
4. The OOD detector scores the input and flags it if it is out of distribution.
5. A trust decision is made: `human_review` if the input is out of distribution,
   otherwise `reliable`, `uncertain` or `abstain` depending on how far the
   probability is from 0.5; `reliable` becomes `uncertain` when too many
   features were imputed.
6. The trace, OOD result and trust decision are saved in a single transaction.

## API endpoints

| Method | Path | Auth header | Purpose |
|---|---|---|---|
| GET | `/health/live` | none | Liveness |
| GET | `/health/ready` | none | Readiness (503 until the model is loaded) |
| GET | `/model/info` | none | Loaded model metadata and `capabilities` flags (`explain_available`, `explain_method`, `what_if_available`, `calibration`, `ood`, `imputation`, `evaluation_report`, `drift_reference`, `registry`) |
| GET | `/model/schema` | none | Input fields of the loaded model (legacy fixed format or dataset schema, with imputation values) |
| POST | `/predict` | `X-Predict-Key`, rate limited | Probabilities, OOD flag and trust decision for 1-128 records; every request is traced |
| POST | `/what-if` | `X-Predict-Key`, rate limited | Change one feature to 1-32 values and see how the probability moves; not stored |
| POST | `/explain` | `X-Predict-Key`, rate limited | Shapley values over the original features for 1-8 records (needs `ML_EXPLAIN_DIR`); exact up to 10 features, otherwise a seeded permutation estimate. `method` and `permutations` in the response say which |
| POST | `/feedback` | `X-Feedback-Key` | Attach the true label to a stored prediction record; the first label is final (409 on conflict, 404 if the record is unknown) |
| GET | `/predictions` | `X-Trace-Read-Key` | Paginated stored predictions, newest first (`limit` 1-100, `offset`); filters `decision` (trust status of any record), `model_sha256`, `artifact_id`, `since` / `until` (ISO time with zone; since inclusive, until exclusive); `total` counts matches |
| GET | `/predictions/{request_id}` | `X-Trace-Read-Key` | One stored trace, including model hash and trust decision |
| GET | `/model/report` | `X-Trace-Read-Key` | Evaluation report of the loaded model (needs `ML_REPORT_DIR`) |
| GET | `/registry` | `X-Trace-Read-Key` | Registered models and the active one (needs `ML_REGISTRY_PATH`) |
| GET | `/registry/models` | `X-Trace-Read-Key` | Paginated registry entries, newest registration first (`limit` 1-100, `offset`, `status`) |
| GET | `/registry/models/{model_sha256}` | `X-Trace-Read-Key` | One registry entry with its events (no local paths) |
| GET | `/runs` | `X-Trace-Read-Key` | Paginated training runs in the runs folder (`ML_RUNS_ROOT`), newest first |
| GET | `/runs/{run_id}` | `X-Trace-Read-Key` | One run: training metrics and history, integrity check, and when available the evaluation report summary, fairness and calibration |
| GET | `/monitoring/drift` | `X-Trace-Read-Key` | PSI of the last `last` (default 500) predictions against the drift reference; `reliable: false` below 100 records |
| GET | `/monitoring/performance` | `X-Trace-Read-Key` | Accuracy, Brier and ECE on labeled records of the served model; `reliable: false` below 100 labeled records |

If the key for an endpoint is not configured, the endpoint returns 503; a missing
or wrong key returns 401; an exceeded rate limit returns 429 with `Retry-After`.
Monitoring only uses predictions from the served model with the same calibration;
drift references built with this version store the calibration bundle hash
(`calibration_sha256`) and dataset/split hashes, and `/monitoring/drift` then
separates traces by that hash (`separated_by: calibration_sha256`). Older
references fall back to the calibrated flag (`separated_by: calibrated_flag`).
`/runs/{run_id}` finds evaluation reports of other runs at
`<parent of ML_REPORT_DIR>/<run_id>/evaluation_report.json`; responses never
contain local file paths. What-if results show how the model behaves; they do not prove that the
change would have that effect in the real world.

## Configuration

| Variable | Default | Description |
|---|---|---|
| `ML_RUN_DIR` | required | Model run directory |
| `ML_TRACE_DB` | required | SQLite file for prediction traces |
| `ML_PREDICT_KEY` | unset (endpoints return 503) | Key for `/predict`, `/what-if`, `/explain` |
| `ML_TRACE_READ_KEY` | unset (endpoints return 503) | Key for read and monitoring endpoints |
| `ML_FEEDBACK_KEY` | unset (endpoint returns 503) | Key for `/feedback` |
| `ML_OOD_DIR` | unset | OOD bundle; enables OOD flags |
| `ML_EXPLAIN_DIR` | unset | Explanation background; enables `/explain` |
| `ML_CALIBRATION_DIR` | unset | Calibration bundle; probabilities are calibrated |
| `ML_REPORT_DIR` | unset | Evaluation report; enables `/model/report` |
| `ML_DRIFT_REFERENCE_DIR` | unset | Drift reference; enables `/monitoring/drift` |
| `ML_REGISTRY_PATH` | unset | Registry file; the service starts only with the active model and serves `/registry` |
| `ML_ABSTAIN_MARGIN` | `0.10` | Trust margin for abstaining |
| `ML_RELIABLE_MARGIN` | `0.30` | Trust margin for reliable predictions; requires `0 <= abstain < reliable <= 0.5` |
| `ML_PREDICTION_LIMIT` | `60` | Requests per window on prediction endpoints |
| `ML_PREDICTION_WINDOW_SECONDS` | `60` | Rate limit window in seconds |
| `ML_STORE_INPUTS` | `false` | Store raw input records (`true` / `false` / `1` / `0`) |
| `ML_INPUT_RETENTION_DAYS` | unset | Retention period for stored inputs (positive integer), reported by `/monitoring/performance`; deletion is done by the purge script |
| `ML_LOG_LEVEL` | `INFO` | Log level |
| `ML_CORS_ORIGINS` | unset (no CORS middleware) | Comma-separated exact origins for a browser UI, e.g. `http://localhost:5173`; wildcards and paths are rejected; credentials are not allowed (keys go in headers) |
| `ML_RUNS_ROOT` | parent of `ML_RUN_DIR` | Folder listed by `/runs` |
| `ML_IMPUTATION_MAX_RELIABLE` | `0` | Imputed features a record may have and still be `reliable` |

Invalid values stop the service at startup. Every optional bundle, report and
reference is bound to the model; if one belongs to another model, the service
refuses to start.

## Security and privacy

- **Separate keys.** Predict, trace-read and feedback keys must all differ; the
  service refuses to start if two are equal. Keys are compared in constant time.
- **Input storage is off by default.** Traces hold probabilities, OOD scores, trust
  decisions and hashes, not features. With `ML_STORE_INPUTS=true`, inputs are
  written to a separate `prediction_inputs` table.
- **Retention purge.** `examples/purge_prediction_inputs.py --db <db> --days 30 --yes`
  deletes only expired `prediction_inputs` rows, after backing up the database file.
  Without `--yes` it only prints counts. It does not run automatically.
- **Request IDs.** Every response carries `X-Request-ID`, including 500 errors, and
  the same ID is written to the logs.
- **JSON logs.** Application logs are single-line JSON with request ID and duration.
- **Body limit.** Bodies larger than 1 MB (by `Content-Length`) are rejected with
  413 before they are read. Chunked uploads without a length are not checked;
  enforce a limit in a reverse proxy as well.
- **No CORS.** No CORS middleware is configured; the API is meant to be called from
  backends, not directly from browsers.
- **Timeouts.** Not enforced inside the app; configure them in the ASGI server or a
  reverse proxy.
- **Fail closed.** Changed artifacts, an inactive registry model or invalid settings
  stop the service at startup.

## Docker

The image (`Dockerfile`) runs the API with Uvicorn (`--factory`, one worker) as a
non-root user (uid 10001), with CPU-only PyTorch and versions pinned by
`requirements/constraints.txt`. No keys are baked into the image.
`docker-compose.yml` mounts the artifacts directory read-only at `/artifacts`
and keeps the trace database in the named volume `trace-db` (`/data/traces`);
the container root filesystem is read-only.

```bash
cp .env.example .env          # set ML_RUN_NAME and the ML_*_KEY values
docker compose up --build -d
docker compose ps             # STATUS should become "healthy"
curl -fsS http://127.0.0.1:8000/health/live
curl -fsS http://127.0.0.1:8000/health/ready
```

Without Compose:

```bash
docker build -t trustworthy-ml-api .
docker volume create trace-db
docker run -d --name trustworthy-ml-api -p 8000:8000 --read-only --tmpfs /tmp \
  -v "$PWD/artifacts:/artifacts:ro" -v trace-db:/data/traces \
  -e ML_RUN_DIR=/artifacts/runs/<run> --env-file .env trustworthy-ml-api
```

Optional bundles take container paths (`ML_OOD_DIR=/artifacts/...`). If you use
`ML_REGISTRY_PATH`, mount the registry file from a writable location. The image
health check calls `/health/live`; CI builds the image and smoke-tests
`/health/live`, `/health/ready` and `/predict`.

## Trace database migrations

The trace database schema is managed with Alembic
(`core_engine/tracing/migrations`). The baseline revision `0001_baseline`
reproduces the pre-Alembic schema (`schema_version` 2) exactly. It upgrades an
empty database, a legacy (v1) database without the later columns, or a v2
database without deleting or changing existing rows; on a v2 database it only
stamps the revision. All steps run in one `BEGIN IMMEDIATE` transaction, so a
failed upgrade leaves the file unchanged.

The API (and `PredictionTraceStore`) upgrades the database automatically at
startup. A database whose `schema_version` or Alembic revision is newer than the
code is refused and left untouched. To run or check migrations by hand
(back up the file first):

```bash
python -m core_engine.tracing.migrate upgrade --db artifacts/traces/predictions.db
python -m core_engine.tracing.migrate current --db artifacts/traces/predictions.db
python -m core_engine.tracing.migrate check   --db artifacts/traces/predictions.db  # exit 1 if not at head
docker compose exec api python -m core_engine.tracing.migrate check --db /data/traces/predictions.db
```

Migrations are forward-only: there is no downgrade; to roll back, restore the
backup.
