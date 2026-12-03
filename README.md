# Trustworthy ML Toolkit

Tools for building machine learning prediction services that can be traced,
explained, questioned and safely refused.

Most ML demos stop at a single accuracy score. This project covers what a real
prediction service also needs:

- **Can I trust this prediction?** Every response carries a trust decision
  (`reliable`, `uncertain`, `abstain`, `human_review`), not just a probability.
- **Is this input like anything the model has seen?** Out-of-distribution (OOD)
  inputs are detected and flagged.
- **Why did the model say that?** Exact Shapley values and what-if queries.
- **Which model answered, and can I prove it?** Every request is stored with the
  SHA-256 of the model that produced it; artifacts are integrity-checked at startup.
- **Is the world changing?** Drift and labeled-performance monitoring compare live
  traffic with a model-bound validation reference.
- **Is the data what we think it is?** CSV data is ingested through a typed
  dataset contract with a quality report and a hashed manifest.

Python 3.11+, NumPy, PyArrow, PyTorch, FastAPI, SQLAlchemy (SQLite).

## Contents

- [Architecture](#architecture)
- [Installation](#installation)
- [Data contract and ingest](#data-contract-and-ingest)
- [Training](#training)
- [Data lineage](#data-lineage)
- [Evaluation report](#evaluation-report)
- [Reliability scripts](#reliability-scripts)
- [Registry and promotion gate](#registry-and-promotion-gate)
- [Running the API](#running-the-api)
- [API endpoints](#api-endpoints)
- [Configuration](#configuration)
- [Security and privacy](#security-and-privacy)
- [Design decisions](#design-decisions)
- [Benchmarks](#benchmarks)
- [Testing and CI](#testing-and-ci)
- [Known limitations](#known-limitations)
- [License](#license)

## Architecture

```text
core_engine/              Python library
  data_pipeline/          Dataset schema, CSV ingest, quality report, manifest,
                          Parquet access, record- and group-based splitting
  features/               Prepared batches, standardization, preprocessing bundle
  ml_engine/              Models (logistic, tabular MLP), training, evaluation and
                          evaluation report, calibration, abstention, Shapley and
                          what-if, fairness and mitigation, robustness, drift,
                          registry and promotion gate
  security/               Integrity manifests, OOD detection (Mahalanobis, kNN)
                          and thresholds, rate limiting
  tracing/                Prediction trace store (SQLAlchemy, SQLite)
fastapi_boilerplate/app/  FastAPI service: settings, access keys, input contract,
                          JSON logging, endpoints
examples/                 Command-line tools (ingest, train, bundles, reports)
tests/                    pytest suite
```

```mermaid
flowchart LR
    csv[("CSV + schema")] --> ingest["Ingest<br/>quality report + manifest"]
    ingest --> train["Training<br/>logistic / MLP"]
    train --> run["Run artifacts<br/>+ integrity manifest"]
    run --> bundles["OOD / calibration / explain bundles<br/>evaluation report, drift reference"]
    run --> reg["Model registry<br/>append-only, gated promotion"]
    reg -. "active model check" .-> api
    run --> api["FastAPI service"]
    bundles --> api
    api --> traces[("Prediction traces<br/>SQLite")]
    traces --> mon["Drift and performance monitoring"]
```

Life of a `/predict` request: body size limit, API key and rate limit, input
validation, model probability, optional calibration, OOD score and flag, trust
decision; the trace, OOD result and trust decision are then saved in one
transaction.

## Installation

Requires Python 3.11 or newer. Base dependencies are NumPy and PyArrow; the rest
are optional extras:

| Extra | Contents |
|---|---|
| `ml` | PyTorch |
| `trees` | scikit-learn (tree baselines for comparison) |
| `dev` | pytest, pytest-cov, ruff |
| `api` | FastAPI, Pydantic 2, Uvicorn, httpx2 (Starlette's `TestClient` backend); pulls in `storage` |
| `storage` | SQLAlchemy 2 and Alembic (prediction trace store and its migrations) |

Linux / macOS:

```bash
git clone https://github.com/Sudekobilay/trustworthy-ml-toolkit.git
cd trustworthy-ml-toolkit
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[ml,trees,dev,api,storage]"
python -m pytest -q
```

Windows PowerShell:

```powershell
git clone https://github.com/Sudekobilay/trustworthy-ml-toolkit.git
cd trustworthy-ml-toolkit
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[ml,trees,dev,api,storage]"
python -m pytest -q
```

On machines without a GPU, CPU-only PyTorch can be installed first with
`python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`
(this is what CI does).

### Dependency pinning

`pyproject.toml` keeps compatible ranges; `requirements/constraints.txt` pins the
tested versions (Linux x86_64, Python 3.11 and 3.12; torch is installed
separately from the CPU index). CI and the Docker image install with it:

```bash
python -m pip install -c requirements/constraints.txt -e ".[ml,trees,dev,api,storage]"
```

To refresh it, resolve the extras for each supported Python version (for example
`pip install --dry-run --report` with `--python-version 3.11` / `3.12`), keep the
versions that differ behind `python_version` markers, and run the full suite.

## Data contract and ingest

`core_engine/data_pipeline/schema.py` defines a `DatasetSchema`: a list of columns,
each with a role (`numerical`, `categorical`, `target`, `id`, `sensitive`), a dtype,
nullability, optional `min` / `max` ranges and the allowed categories. Exactly one
target is required. `sensitive` columns are kept in the data for fairness analysis
but are never model inputs.

`examples/ingest_dataset.py` validates a CSV against a schema and writes an
ingested dataset directory containing:

- `<name>_v<version>.parquet`: the validated data
- `schema.json`: the contract used
- `quality_report.json`: per-column quality statistics
- `dataset_manifest.json`: SHA-256 hashes of the files above

Training verifies these hashes before reading the data
(`examples/verify_dataset.py` checks them on demand).

Quality checks run vectorized with `pyarrow.compute` (null / empty, wrong type,
NaN, inf, range, unknown category). Values the vectorized path cannot reproduce
exactly (non-ASCII text, spellings such as `nan`, `1_000`, `+5`, integers beyond
2^53, unusual Arrow types) fall back to the row-by-row reference checks, so counts,
dropped/rejected rows and the written Parquet are identical to the previous
implementation (`tests/test_quality_vectorized.py` compares both on random and
edge-case batches and on Parquet bytes).

`quality_report.json` also contains a report-only profile of the written rows
(the invalid-row policy ignores it):

- `duplicate_rows`: exact duplicate rows, counted with a vectorized 64-bit hash
  over all columns (a hash collision could over-count; probability about
  n^2 / 2^65).
- `outliers`: per `numerical` column, values outside
  `[Q1 - 1.5*IQR, Q3 + 1.5*IQR]` (numpy linear quantiles over non-null values);
  `outlier_rule` states the rule.

### Several files, formats and appends

```bash
# CSV, JSON Lines (.jsonl/.ndjson) and Parquet with the same columns -> one dataset
python examples/ingest_dataset.py --input part1.csv part2.jsonl part3.parquet \
    --schema schema.json --out data/my_ingested

# Later: add only files that were not ingested before (by SHA-256)
python examples/ingest_dataset.py --input part3.parquet part4.csv \
    --out data/my_ingested --append
```

- Inputs are read in sorted path order, so the result does not depend on the
  order given. Two inputs with identical content are refused. JSON Lines files
  are read whole, and Arrow infers one type per key.
- The manifest keeps every old field and adds `sources` (file, format, SHA-256,
  rows read / valid, part), `parts` (file, SHA-256, rows, in order),
  `dataset_sha256` and `append_history`. `source_file` / `source_sha256` are set
  only when there is exactly one source.
- `--append` first verifies the dataset, skips sources whose SHA-256 is already
  recorded, writes the new rows to one new part
  (`<name>_v<version>.part-0001.parquet`, plus `quality_report.part-0001.json`)
  under a temporary name, renames it into place and finally replaces
  `dataset_manifest.json` atomically. Existing files are never modified or
  deleted; if the append fails (for example `invalid_row_policy=reject`), the
  dataset is unchanged. The schema is the dataset's own `schema.json`
  (`--schema`, if given, must match it). Duplicate and outlier counts of an
  append describe that part only.
- Dataset identity: `dataset_sha256` equals the Parquet SHA-256 for a single
  part (so existing datasets and runs keep their hashes) and is the SHA-256 of
  the ordered `[file, sha256]` list of parts otherwise. `verify_dataset` checks
  every part, the per-part and total row counts and `dataset_sha256`; manifests
  written before this change (no `parts`) verify as one part. Training reads all
  parts in order (row positions continue across parts) and lineage records
  `dataset_sha256` and the parts; `lineage verify` re-hashes each part. An
  append changes `dataset_manifest.json`, so `lineage verify` of a run trained
  before the append reports the dataset link as broken (the data changed).

### Draft schema inference

```bash
python -m core_engine.data_pipeline.infer_schema sample.csv --out schema.draft.json \
    [--target label] [--max-categories 20] [--max-rows 100000]
```

Writes a loadable draft `DatasetSchema` and `schema.draft.json.notes.json`
listing every guess; it never overwrites either file. It infers dtype,
nullability, the observed `min` / `max` for numerical columns, sorted categories
for string / bool columns up to `--max-categories` distinct values (other string
columns are left out), `id` for unique integer `id` / `*_id` columns and the
target (`--target`, else a name such as `label` / `target`, else the last
column). It never marks a column `sensitive`; names that look sensitive (sex,
race, age, ...) are listed in the notes for review.

### Example: UCI Adult

`examples/adult_schema.json` is a contract for the UCI Adult dataset.
`examples/download_adult.py` downloads `adult.data`, verifies its SHA-256 and
writes a clean CSV. The expected hash must be pinned by the caller with `--sha256`
or the `ADULT_SHA256` environment variable; without it the script fails closed.
To obtain the value once, run with `--print-sha256` on a trusted network, compare it
with an independent source, then pin it.

```bash
# Print the hash of a fresh download (no conversion), then pin it
python examples/download_adult.py --out data/adult --print-sha256
python examples/download_adult.py --out data/adult --sha256 <expected-sha256>

python examples/ingest_dataset.py --csv data/adult/adult.csv \
    --schema examples/adult_schema.json --out data/adult_ingested
```

In PowerShell, use a backtick (`` ` ``) instead of `\` for line continuation, or
write each command on one line.

#### Adult results

Measured on the user's machine (Windows, CPU) on 2026-12-03 with the commands
below; numbers are copied from the printed evaluation report of run
`tabular_4dlyd8bm` (10 epochs, seed 42). `adult.data` had SHA-256
`5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d`; ingest
accepted all 32,561 rows (24 exact duplicates reported). The fairness group is
`sex`, chosen automatically as the sensitive column whose smallest group is
largest; `race` is reported as a slice.

| Split | Count | ROC-AUC | PR-AUC | Brier | ECE | DP gap | EO gap |
|---|---|---|---|---|---|---|---|
| Validation | 4737 | 0.906 | 0.769 | 0.100 | 0.007 | 0.188 | 0.142 |
| Test | 4905 | 0.900 | 0.753 | 0.107 | 0.018 | 0.179 | 0.104 |

Abstention (predictions within the margin of 0.5 are withheld):

| Split | Margin | Coverage | Accuracy |
|---|---|---|---|
| Validation | 0.1 | 0.909 | 0.887 |
| Validation | 0.3 | 0.688 | 0.948 |
| Test | 0.1 | 0.912 | 0.872 |
| Test | 0.3 | 0.681 | 0.943 |

The demographic parity and equalized odds gaps by `sex` are substantial; the
model is not fairness-mitigated (see `examples/fairness_mitigation.py`).

To reproduce (PowerShell, one command per line):

```powershell
$env:ADULT_SHA256 = "5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d"
python examples/download_adult.py --out data/adult
python examples/ingest_dataset.py --csv data/adult/adult.csv --schema examples/adult_schema.json --out data/adult_ingested
python examples/verify_dataset.py data/adult_ingested
python examples/train_from_dataset.py --dataset data/adult_ingested --runs-root artifacts/runs --epochs 10
# the previous command prints the run directory
python examples/build_evaluation_report.py --run-dir artifacts/runs/<run>
Remove-Item Env:ADULT_SHA256
```

## Training

Synthetic data (original demo pipeline, features `feature_1`, `feature_2`,
`category_id`):

```bash
python examples/train_tabular.py
```

Schema-based training on an ingested dataset:

```bash
python examples/train_from_dataset.py --dataset data/adult_ingested \
    --runs-root artifacts/runs --epochs 10 [--group-column <column>]
```

Other options: `--batch-size`, `--learning-rate`, `--seed`. With `--group-column`
the data is split by that column so that no group spans train, validation and test.
The `DatasetSchema`, its SHA-256 and the split group column are bound into the run's
`report.json`, which `integrity_manifest.json` covers. The command prints the run
directory.

## Data lineage

Every training run (`train_from_dataset` and `examples/train_tabular.py`)
embeds a lineage record in `report.json` (so `integrity_manifest.json`
covers it; no new run file). The chain is: model artifact (manifest SHA-256,
the registry id) <- training config hash + `preprocessing.json` hash <- split
record (algorithm, seed, group column, per-split count and an
order-independent SHA-256 of record ids) <- dataset (Parquet, schema and
source-file SHA-256).

```bash
python -m core_engine.ml_engine.lineage show   --run-dir artifacts/runs/<id> [--json]
python -m core_engine.ml_engine.lineage verify --run-dir artifacts/runs/<id> [--data-root data/ingested/adult]
```

`verify` recomputes every link (manifest, dataset files, schema, split ids)
and exits 0 (all OK), 1 (names the first broken link) or 2 (dataset files
not available: unverifiable). The registry (`list`, `GET /registry`) and
`GET /model/info` show a `lineage` summary (dataset/schema/split hashes)
only for runs that have one; older runs are unchanged.

## Evaluation report

```bash
python examples/build_evaluation_report.py --run-dir artifacts/runs/<run>
```

Writes `artifacts/reports/<model>/evaluation_report.json`, bound to the model's
manifest SHA-256; an existing report is never overwritten. It contains validation
and test metrics (ROC-AUC, PR-AUC, Brier, ECE), per-slice metrics (each slice
reports `n` and positive rate and is marked reliable only above a minimum sample
count) and an `environment` block (Python, platform, key library versions, git
commit). The API serves it at `/model/report`.

### Results

Taken from the evaluation report of the current synthetic-data model (manifest
SHA-256 `b1e08109...f8a5b`, created 2026-12-02). The fairness group is the
synthetic `category_id`, not a demographic attribute.

| Split | Count | ROC-AUC | PR-AUC | Brier | ECE | DP gap | EO gap |
|---|---|---|---|---|---|---|---|
| Validation | 14774 | 0.840 | 0.845 | 0.163 | 0.008 | 0.263 | 0.180 |
| Test | 14994 | 0.834 | 0.845 | 0.166 | 0.011 | 0.283 | 0.193 |

Abstention on the test split (predictions with a probability within the margin
of 0.5 are withheld):

| Margin | Coverage | Accuracy |
|---|---|---|
| 0.0 | 1.000 | 0.753 |
| 0.1 | 0.819 | 0.795 |
| 0.2 | 0.635 | 0.841 |
| 0.3 | 0.433 | 0.894 |
| 0.4 | 0.213 | 0.945 |

## Reliability scripts

All live in `examples/`, take `--run-dir` and write JSON outputs that are never
overwritten. They do not change the served model.

| Script | Purpose |
|---|---|
| `robustness_report.py` | Gaussian noise, missingness (train-mean imputation) and covariate shift on raw numeric features; metric deltas vs. clean data |
| `compare_calibration.py` | Temperature, Platt and isotonic calibration fitted on validation, compared on test (ECE, Brier, log-loss) |
| `compare_ood.py` | Raw Mahalanobis, standardized Mahalanobis and kNN distance; AUROC against synthetic shifted / noised samples |
| `fairness_mitigation.py` | Group-specific thresholds fitted on validation (equal TPR or demographic parity within a tolerance), applied to test; accuracy, DP gap and EO gap before and after (`--group-column`, e.g. `sex`) |
| `fairness_report.py` | Demographic parity and equalized odds by group |
| `build_bound_calibration.py` | Model-bound temperature scaling bundle (for `ML_CALIBRATION_DIR`) |
| `build_bound_ood.py` | Model-bound OOD bundle (for `ML_OOD_DIR`) |
| `build_explanation_background.py` | Model-bound Shapley background sampled from train (for `ML_EXPLAIN_DIR`; `--size`, `--seed`) |
| `build_drift_reference.py` | Model-bound drift reference from validation (for `ML_DRIFT_REFERENCE_DIR`; `--ood-dir`, optional `--calibration-dir`, `--with-features`) |
| `drift_report.py` | Offline drift report from a trace database |

For synthetic runs, `category_id` serves as the group column; it is not a
demographic attribute and is used only for demonstration.

## Registry and promotion gate

The registry (`artifacts/registry/events.jsonl` by default) is append-only:
register, promote, rollback, list.

```bash
python examples/model_registry.py register --run-dir artifacts/runs/<run> --note "..."
python examples/model_registry.py promote --sha <sha256>
python examples/model_registry.py promote --sha <sha256> --override-reason "..."
python examples/model_registry.py rollback --note "..."
python examples/model_registry.py list
```

`promote` is gated by the model's evaluation report: `--min-roc-auc` (default 0.7),
`--max-ece` (default 0.1), optional `--max-fairness-gap`, checked on `--gate-split`
(default `test`). A failed gate blocks promotion unless `--override-reason` is
given; the reason is recorded in the registry event.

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
Models trained on synthetic data keep the `feature_1` / `feature_2` / `category_id`
format.

### Docker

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

### Trace database migrations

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

## API endpoints

| Method | Path | Auth header | Purpose |
|---|---|---|---|
| GET | `/health/live` | none | Liveness |
| GET | `/health/ready` | none | Readiness (503 until the model is loaded) |
| GET | `/model/info` | none | Loaded model metadata |
| POST | `/predict` | `X-Predict-Key`, rate limited | Probabilities, OOD flag and trust decision for 1-128 records; every request is traced |
| POST | `/what-if` | `X-Predict-Key`, rate limited | Change one feature to 1-32 values and see how the probability moves; not stored |
| POST | `/explain` | `X-Predict-Key`, rate limited | Exact Shapley values for 1-8 records (needs `ML_EXPLAIN_DIR`) |
| POST | `/feedback` | `X-Feedback-Key` | Attach the true label to a stored prediction record; the first label is final (409 on conflict, 404 if the record is unknown) |
| GET | `/predictions` | `X-Trace-Read-Key` | Paginated stored predictions, newest first (`limit` 1-100) |
| GET | `/predictions/{request_id}` | `X-Trace-Read-Key` | One stored trace, including model hash and trust decision |
| GET | `/model/report` | `X-Trace-Read-Key` | Evaluation report of the loaded model (needs `ML_REPORT_DIR`) |
| GET | `/registry` | `X-Trace-Read-Key` | Registered models and the active one (needs `ML_REGISTRY_PATH`) |
| GET | `/monitoring/drift` | `X-Trace-Read-Key` | PSI of the last `last` (default 500) predictions against the drift reference; `reliable: false` below 100 records |
| GET | `/monitoring/performance` | `X-Trace-Read-Key` | Accuracy, Brier and ECE on labeled records of the served model; `reliable: false` below 100 labeled records |

If the key for an endpoint is not configured, the endpoint returns 503; a missing
or wrong key returns 401; an exceeded rate limit returns 429 with `Retry-After`.
Monitoring only uses predictions from the served model with the same calibration
setting. What-if results show how the model behaves; they do not prove that the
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

## Design decisions

- **Trees are compared but not served.** Loading pickled models allows arbitrary
  code execution.
- **Exact Shapley values instead of the SHAP library.** With few features, exact
  values are affordable and easier to verify in tests.
- **Trust before accuracy.** The service may answer `abstain` or `human_review`;
  a refused prediction is better than a confident wrong one.
- **Validation for choices, test for reporting.** Calibration, OOD and fairness
  thresholds are fitted on validation and evaluated on test.

## Benchmarks

`benchmarks/` is a reproducible scalability runner. For each size it
generates a synthetic CSV (setup, not timed) matching `synthetic_schema()`,
ingests it once, trains one small model (5,000 rows, 2 epochs) and then
times each step in a fresh subprocess, so peak memory is per step:

| Step | What is measured |
|---|---|
| `ingest` | `ingest_csv` (chunked CSV -> validated Parquet + quality report + manifest, incl. duplicate/outlier profile) |
| `validate` | `verify_dataset` (manifest/Parquet/schema hashes) |
| `preprocess` | `StreamingStandardizer` fit + transform over all rows |
| `predict` | `TabularPredictor.predict_proba` in batches of 65,536 rows |
| `lineage_verify` | Parquet SHA-256 + split recompute (the data-heavy part of `lineage verify`) |
| `read_pyarrow` / `read_pandas` | whole-CSV read (pandas is skipped when not installed) |

Metrics: wall time, rows/s, CPU time (user+sys), peak RSS
(`resource.getrusage` on Unix, `psutil` if installed on Windows, otherwise
`n/a`), input/output sizes; the median of `--repeats` runs (default 3).
The results JSON contains environment info and the git commit; each run
writes a new `results_<UTC timestamp>.json` and never overwrites one.

```bash
python -m benchmarks.run --rows 100000 1000000 5000000 10000000 \
    --out /tmp/bench_data --seed 0 [--steps ingest predict] [--repeats 3]
python -m benchmarks.report /tmp/bench_data/results_<timestamp>.json
```

Tests run the runner on 1,000 rows; the heavy test runs only with
`RUN_HEAVY_BENCHMARKS=1`.

### Measured results

Machine: 4 vCPU Linux VM, 16 GB RAM, no swap, Python 3.13, CPU-only torch.
Commit `9bd8b5b1bccb39df60548ccb192a4665ee43a90c`, Python 3.13.18, Linux-6.18.44-fc-v1157-x86_64-with-glibc2.39, 4 CPUs; median of 3 runs, seed 0.

| Rows | Step | Wall (s) | Rows/s | CPU (s) | Peak RSS (MiB) | Input (MiB) | Output (MiB) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 100,000 | ingest | 0.381 | 262,484 | 0.47 | 126.9 | 2.7 | 2.5 |
| 100,000 | validate | 0.010 | 9,669,577 | 0.04 | 68.5 | 2.5 | n/a |
| 100,000 | preprocess | 0.057 | 1,745,698 | 0.06 | 572.2 | 2.5 | n/a |
| 100,000 | predict | 0.113 | 888,808 | 0.21 | 585.4 | 2.5 | n/a |
| 100,000 | lineage_verify | 0.240 | 417,067 | 0.23 | 562.5 | 2.5 | n/a |
| 100,000 | read_pyarrow | 0.023 | 4,363,587 | 0.08 | 89.4 | 2.7 | n/a |
| 1,000,000 | ingest | 1.473 | 678,914 | 1.47 | 180.0 | 28.3 | 25.0 |
| 1,000,000 | validate | 0.057 | 17,555,671 | 0.20 | 68.6 | 25.0 | n/a |
| 1,000,000 | preprocess | 0.474 | 2,110,180 | 0.47 | 601.8 | 25.0 | n/a |
| 1,000,000 | predict | 0.224 | 4,465,158 | 0.69 | 613.6 | 25.0 | n/a |
| 1,000,000 | lineage_verify | 2.357 | 424,273 | 2.34 | 623.0 | 25.0 | n/a |
| 1,000,000 | read_pyarrow | 0.084 | 11,895,482 | 0.34 | 187.6 | 28.3 | n/a |
| 5,000,000 | ingest | 18.102 | 276,210 | 18.05 | 175.9 | 145.6 | 124.8 |
| 5,000,000 | validate | 0.243 | 20,576,842 | 0.36 | 68.8 | 124.8 | n/a |
| 5,000,000 | preprocess | 2.448 | 2,042,370 | 2.41 | 702.0 | 124.8 | n/a |
| 5,000,000 | predict | 1.296 | 3,857,187 | 4.07 | 708.4 | 124.8 | n/a |
| 5,000,000 | lineage_verify | 12.073 | 414,136 | 11.93 | 899.8 | 124.8 | n/a |
| 5,000,000 | read_pyarrow | 0.502 | 9,954,270 | 1.97 | 614.2 | 145.6 | n/a |
| 10,000,000 | ingest | 16.069 | 622,333 | 16.11 | 287.9 | 292.3 | 249.5 |
| 10,000,000 | validate | 0.569 | 17,565,889 | 0.61 | 69.4 | 249.5 | n/a |
| 10,000,000 | preprocess | 4.965 | 2,013,911 | 4.87 | 827.2 | 249.5 | n/a |
| 10,000,000 | predict | 2.189 | 4,567,280 | 7.61 | 816.0 | 249.5 | n/a |
| 10,000,000 | lineage_verify | 22.073 | 453,050 | 21.85 | 1243.1 | 249.5 | n/a |
| 10,000,000 | read_pyarrow | 0.745 | 13,422,715 | 2.93 | 1156.9 | 292.3 | n/a |

Notes:

- The 1M and 10M `ingest` rows were re-measured on 2026-12-03 after vectorizing
  the quality checks (same machine type, base commit `337b3bb` plus the P2
  changes, Python 3.13.18, median of 3). Measured back to back on that day, the
  unmodified `337b3bb` code took 3.732 s (1M, 170.5 MiB) and 37.761 s (10M,
  180.7 MiB). The new ingest also runs the report-only duplicate/outlier
  profile, which reads the written Parquet once more and holds one 64-bit hash
  per row plus one numerical column in memory (higher peak RSS at 10M). Other
  rows are from the earlier commit above.
- Single machine, synthetic data, one seed; numbers are indicative only.
- All four sizes (100K, 1M, 5M, 10M rows) were measured. `read_pandas`
  was skipped: pandas is not a project dependency.
- Peak RSS of `preprocess`, `predict` and `lineage_verify` includes about
  500 MiB for importing torch (RSS before the step is 510-540 MiB vs about 60 MiB for ingest).
- Bottlenecks: `ingest` (~620-680K rows/s, one core, previously ~300K rows/s
  with per-value Python checks) is now dominated by CSV parsing, the numeric
  regex check and Parquet writing. `lineage_verify`
  (~420K rows/s) computes one SHA-256 per record id in Python and keeps all
  ids in memory (1.2 GiB peak at 10M rows). `predict`, `preprocess` and
  `validate` scale linearly at millions of rows/s.
- The split recompute in `lineage verify` used to read and verify the
  dataset once per split (three passes). It now reads it once and assigns
  each id (same result, tested): 7.2 s -> 2.0 s on 1M rows. Group-column
  splits still use the per-split path.

## Testing and CI

```bash
python -m pytest -q
python -m ruff check .
python -m pytest -q -m "not integration"   # skip the real-uvicorn end-to-end test
```

`tests/test_e2e_uvicorn.py` starts a real Uvicorn process on a free port with a
temporary model and database and runs predict, feedback, `/monitoring/performance`
and `/predictions` over HTTP. It is skipped when Uvicorn is not installed.

GitHub Actions (`.github/workflows/ci.yml`) runs on every push and pull request:
ruff and the full test suite on Ubuntu with Python 3.11 and 3.12 (3.12 with
coverage for `core_engine` and `fastapi_boilerplate`), and on Windows with
Python 3.12, using CPU-only PyTorch, all extras and the pinned constraints. A
`docker` job builds the image and smoke-tests the running container.

## Known limitations

- The prediction rate limit is an in-memory sliding window inside one process.
  It is not shared between Uvicorn workers, containers or replicas, and resets on
  restart (there is no Redis or other shared store). Run one worker per
  container (as the image does) or enforce limits at a gateway.
- The trace store is a single SQLite file: run one writer container per volume.

- `/explain` returns 503 for the Adult model: exact Shapley explanations support a
  background with a single categorical feature, and Adult has several.
- For endpoints validated against a dataset schema at runtime (`/predict`,
  `/what-if`, `/explain`), the OpenAPI docs do not show the request body model.
- Some older example scripts ignore the group split recorded by `--group-column`
  and rebuild record-based splits.
- The pipeline does not impute missing values; nulls in non-nullable columns are
  rejected.

## License

Released under the MIT License. See [LICENSE](LICENSE).
