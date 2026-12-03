# Trustworthy ML Toolkit

**Prediction services that can be traced, explained, questioned and safely refused.**

A toolkit for building machine learning prediction services that know when not to answer.
Every prediction comes with a trust decision, an out-of-distribution check,
an exact explanation and a permanent trace of the model that produced it.

<sub>Python 3.11+ &nbsp;·&nbsp; PyTorch &nbsp;·&nbsp; FastAPI &nbsp;·&nbsp; SQLite &nbsp;·&nbsp; 365 tests</sub>

---

## Why this project?

Most ML demos stop at a single accuracy score. Real prediction services need more:

- **Can I trust this prediction?** Every response carries a trust decision
  (`reliable`, `uncertain`, `abstain`, `human_review`), not just a probability.
- **Is this input like anything the model has seen?** Out-of-distribution
  inputs are detected and flagged.
- **Why did the model say that?** Exact Shapley values explain each prediction.
- **Which model answered, and can I prove it?** Every request is stored with the
  SHA-256 of the model that produced it; artifacts are integrity-checked at startup.
- **Is the world changing?** Drift monitoring compares live traffic with a saved
  validation reference.

## Contents

- [Features](#features)
- [Architecture](#architecture)
- [Quick start](#quick-start)
- [API](#api)
- [Results](#results)
- [Design decisions](#design-decisions)
- [Production notes](#production-notes)
- [Project structure](#project-structure)
- [Roadmap](#roadmap)
- [Development](#development)

## Features

| Area | What it does | Status |
|---|---|---|
| Data pipeline | Batch-based Parquet access, reproducible train / validation / test splits, scaling fitted on train only | Done |
| Models | PyTorch logistic regression baseline and tabular MLP with category embeddings | Done |
| Integrity | SHA-256 manifest for every artifact; tampered files stop the service | Done |
| Evaluation | ROC-AUC, PR-AUC, error analysis, tree-model comparison; validation and test report saved as a model-bound artifact | Done |
| Calibration | Brier score, ECE; temperature scaling bound to the model and applied by the API | Done |
| Explainability | Exact Shapley values (own implementation) and what-if queries, both served by the API | Done |
| OOD detection | Mahalanobis distance with a quantile threshold | Done |
| Trust policy | Abstention margins, configurable at startup | Done |
| Fairness | Demographic parity and equalized odds by group | Done |
| Model registry | Append-only: register, promote, retire, rollback | Done |
| Traceability | SQLite traces with model hash, OOD result and trust decision | Done |
| Drift | PSI of probabilities and OOD scores, OOD flag rate, against a model-bound reference (read-only) | Done |
| API | FastAPI with API keys, rate limiting and body size limit | Done |
| User interface | Client for predictions, explanations and monitoring | Planned |

## Architecture

```mermaid
flowchart LR
    data[("Parquet data")] --> train["Training<br/>logistic / MLP"]
    train --> run["Model artifacts<br/>+ integrity manifest"]
    data --> ood["OOD bundle"]
    data --> bg["Explanation background"]
    data --> cal["Calibration bundle"]
    data --> ref["Evaluation report<br/>drift reference"]
    run --> reg["Model registry<br/>append-only"]
    reg -. "active model check" .-> api
    run --> api["FastAPI service"]
    ood --> api
    bg --> api
    cal --> api
    ref --> api
    api --> traces[("Prediction traces<br/>SQLite")]
    traces --> drift["Drift monitoring<br/>read-only"]
```

**Life of a `/predict` request**

```mermaid
flowchart TD
    req["POST /predict"] --> size["Body size limit"]
    size --> auth["API key + rate limit"]
    auth --> val["Input validation"]
    val --> model["Model probability"]
    model --> calib["Calibration (optional)"]
    calib --> oodc["OOD score and flag"]
    oodc --> trust["Trust decision<br/>reliable / uncertain / abstain / human_review"]
    trust --> save["Save trace, OOD result and trust<br/>in one transaction"]
    save --> resp["Response"]
```

## Quick start

Requires Python 3.11 or newer.

```bash
git clone https://github.com/Sudekobilay/trustworthy-ml-toolkit.git
cd trustworthy-ml-toolkit
python -m pip install -e ".[ml,trees,dev,api]"
python -m pytest -q
```

Start the API (after training a model and creating its artifacts):

```bash
export ML_RUN_DIR=artifacts/runs/<run>
export ML_TRACE_DB=$PWD/artifacts/traces/predictions.db
export ML_PREDICT_KEY=<random-key>
export ML_TRACE_READ_KEY=<another-random-key>
python -m uvicorn fastapi_boilerplate.app.main:create_app --factory --port 8000
```

### Configuration

| Variable | Required | Description |
|---|---|---|
| `ML_RUN_DIR` | yes | Model artifact directory |
| `ML_TRACE_DB` | yes | SQLite file for prediction traces |
| `ML_PREDICT_KEY` | yes | Key for `/predict`, `/explain` and `/what-if` (`X-Predict-Key`) |
| `ML_TRACE_READ_KEY` | yes | Key for read endpoints (`X-Trace-Read-Key`); must differ from the predict key |
| `ML_OOD_DIR` | no | OOD bundle; enables OOD flags |
| `ML_EXPLAIN_DIR` | no | Explanation background; enables `/explain` |
| `ML_CALIBRATION_DIR` | no | Calibration bundle; probabilities are calibrated |
| `ML_REPORT_DIR` | no | Evaluation report; enables `/model/report` |
| `ML_DRIFT_REFERENCE_DIR` | no | Drift reference; enables `/monitoring/drift` |
| `ML_REGISTRY_PATH` | no | Registry file; the service starts only with the active model and serves `/registry` |
| `ML_ABSTAIN_MARGIN` | no | Trust margin for abstaining (default 0.10) |
| `ML_RELIABLE_MARGIN` | no | Trust margin for reliable predictions (default 0.30) |
| `ML_PREDICTION_LIMIT`, `ML_PREDICTION_WINDOW_SECONDS` | no | Rate limit for prediction endpoints (default 60 per 60 s) |

Every optional bundle, report and reference is bound to the model. If one belongs
to another model, the service refuses to start.

### End-to-end example: UCI Adult (ingest -> train -> serve)

```bash
# 1. Download adult.data and verify its SHA-256 (pin the value you trust;
#    --print-sha256 shows the hash of a fresh download without converting).
python examples/download_adult.py --out data/adult --sha256 <expected-sha256>

# 2. Validate against the Adult contract -> Parquet + schema + quality report + manifest
python examples/ingest_dataset.py --csv data/adult/adult.csv \
    --schema examples/adult_schema.json --out data/adult_ingested

# 3. Train; the DatasetSchema and its SHA-256 are bound into report.json
#    (covered by integrity_manifest.json). race and sex are `sensitive`:
#    kept in the data for fairness analysis, never model inputs.
python examples/train_from_dataset.py --dataset data/adult_ingested

# 4. Serve the printed run directory
export ML_RUN_DIR=artifacts/runs/<run>
python -m uvicorn fastapi_boilerplate.app.main:create_app --factory --port 8000
```

For a schema-bound model, request records use the schema's feature names and raw
category values; unknown categories, out-of-range numbers, missing/extra fields
(including sensitive columns) return 422:

```json
{"records": [{"age": 39, "workclass": "State-gov", "fnlwgt": 77516,
  "education": "Bachelors", "education_num": 13, "marital_status": "Never-married",
  "occupation": "Adm-clerical", "relationship": "Not-in-family", "capital_gain": 2174,
  "capital_loss": 0, "hours_per_week": 40, "native_country": "United-States"}]}
```

`/what-if` takes `{"record": {...}, "feature": "education", "values": ["Masters"]}`.
`/explain` needs an explanation background whose columns match the schema (one
categorical feature), otherwise it returns 503. Models trained before schemas
existed keep the original `feature_1` / `feature_2` / `category_id` format.

## API

| Method | Path | Description |
|---|---|---|
| GET | `/health/live`, `/health/ready` | Liveness and readiness |
| GET | `/model/info` | Loaded model metadata |
| POST | `/predict` | Probabilities, OOD flag and trust status; every request is traced |
| POST | `/explain` | Exact Shapley values for up to 8 records |
| POST | `/what-if` | Change one feature to 1-32 values and see how the probability moves; not stored |
| GET | `/predictions` | Paginated list of stored predictions, newest first (read key) |
| GET | `/predictions/{request_id}` | Stored trace, including model hash and trust decision (read key) |
| GET | `/model/report` | Saved validation and test report of the loaded model (read key) |
| GET | `/registry` | Registered models and the active one, read-only (read key) |
| GET | `/monitoring/drift` | PSI of recent predictions against the validation reference (read key) |

`POST` endpoints use the predict key and the rate limit. What-if results show how
the model behaves; they do not prove that the change would have that effect in the
real world.

## Results

Model comparison on the validation split, synthetic data.

| Model | Parameters | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|---|
| MLP | 749 | **0.840** | **0.845** | **0.163** |
| Random forest | - | 0.838 | 0.842 | 0.164 |
| Decision tree | - | 0.821 | 0.813 | 0.172 |

**Final evaluation of the served MLP**

Generated by `examples/build_evaluation_report.py` and served by `/model/report`.
The test split was used once, after all choices were made on validation.

| Split | Records | ROC-AUC | PR-AUC | Brier | ECE |
|---|---|---|---|---|---|
| Validation | 14,774 | 0.840 | 0.845 | 0.163 | 0.008 |
| Test | 14,994 | 0.834 | 0.845 | 0.166 | 0.011 |

**Abstention trade-off (test split)**

| Margin | Coverage | Accuracy on covered |
|---|---|---|
| 0.10 | 81.9 % | 79.5 % |
| 0.30 | 43.3 % | 89.4 % |

- The logistic baseline (7 parameters) performs about as well as the MLP.
  All models reach the same ceiling, so the limit comes from the data.
- Train, validation and test scores differ by about 0.01: no overfitting, and the
  trust margins chosen on validation hold on the test split.
- Fairness by category on the test split: demographic parity difference 0.283,
  equalized odds difference 0.193. The toolkit reports these gaps; it does not
  correct them.

> The dataset is synthetic. These numbers show how the toolkit works,
> not how a real model would perform.

## Design decisions

- **Trees are compared but not served.** They gave no improvement over the MLP,
  and loading pickled models allows arbitrary code execution.
- **Exact Shapley values instead of the SHAP library.** With few features, exact
  values are affordable and easier to verify in tests.
- **Input features are not stored in traces.** Drift is measured on predictions
  and OOD scores only, to keep personal data out of the database.
- **Fail closed.** Changed artifacts, an inactive registry model or invalid trust
  margins stop the service at startup instead of serving silently.
- **Trust before accuracy.** The service may answer "abstain" or "human_review";
  a refused prediction is better than a confident wrong one.

## Production notes

- Request bodies larger than 1 MB (by `Content-Length`) are rejected with 413
  before they are read. Chunked uploads without a length are not checked by the
  app; enforce a body limit in a reverse proxy as well.
- Request timeouts are not enforced inside the app, because a running model call
  cannot be safely interrupted in Python. Configure them in the ASGI server or a
  reverse proxy (for example nginx `proxy_read_timeout`).
- Drift monitoring needs real, varied traffic. With a few test requests its PSI
  values are not meaningful; it reports `reliable: false` below 100 records.
  Only predictions from the served model with the same calibration setting as the
  reference are compared.

## Project structure

```text
core_engine/            Python library
  data_pipeline/        Parquet access and splitting
  features/             Prepared batches and preprocessing
  ml_engine/            Models, evaluation, explanation, registry, drift
  security/             Integrity checks, OOD detection, rate limiting
  tracing/              Prediction trace store (SQLite)
fastapi_boilerplate/    FastAPI service
examples/               Command-line tools
tests/                  365 tests
```

## Roadmap

- [x] Training, evaluation and calibration
- [x] Explainability, OOD detection, trust policy, fairness
- [x] Registry with rollback, traceability and drift monitoring
- [x] FastAPI backend with reports, registry, what-if and drift endpoints
- [ ] CORS and user interface
- [ ] Controlled retraining, drift alerts and scheduling

## Development

```bash
python -m pytest -q
python -m ruff check .
```

Command-line tools:

```bash
python examples/model_registry.py list
python examples/model_registry.py rollback --note "reason"
python examples/compare_trees.py --run-dir <run-dir>
python examples/build_evaluation_report.py --run-dir <run-dir>
python examples/build_drift_reference.py --run-dir <run-dir> --ood-dir <ood-dir> [--calibration-dir <cal-dir>]
python examples/drift_report.py --run-dir <run-dir> --ood-dir <ood-dir> --db <traces.db>
```

A GitHub Actions workflow runs ruff and the full test suite on Python 3.11 and 3.12
on every push.

## License

No license has been chosen yet. All rights reserved by the author.