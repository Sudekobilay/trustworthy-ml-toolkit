# Trustworthy ML Toolkit

Tools for building machine learning prediction services that can be traced,
explained, questioned and safely refused. Most ML demos stop at a single
accuracy score; this project also covers what a real prediction service needs:
a trust decision per prediction, out-of-distribution detection, explanations,
provable model identity, drift monitoring and a typed data contract.

Python 3.11+, NumPy, PyArrow, PyTorch, FastAPI, SQLAlchemy (SQLite).

## Key capabilities

Data

- CSV, JSON Lines and Parquet ingest through a typed dataset contract, with a
  quality report and a hashed manifest; append-only multi-file datasets.
- Draft schema inference and data lineage from model artifact back to source files.

Modeling and evaluation

- Logistic and tabular MLP models; record- or group-based splits.
- Evaluation report bound to the model (ROC-AUC, PR-AUC, Brier, ECE, per-slice metrics).
- Calibration, robustness, fairness reports and fairness mitigation scripts.

Trust and reliability

- Every response carries a trust decision (`reliable`, `uncertain`, `abstain`,
  `human_review`), not just a probability.
- OOD detection (Mahalanobis, kNN) flags inputs unlike the training data.
- Exact Shapley values and what-if queries.

Serving and operations

- FastAPI service; every request is stored with the SHA-256 of the model that
  produced it, and artifacts are integrity-checked at startup.
- Drift and labeled-performance monitoring against a model-bound validation reference.
- Append-only model registry with a promotion gate; Docker image and Alembic
  migrations for the trace database.

## Results

UCI Adult, run `tabular_4dlyd8bm` (10 epochs, seed 42), measured on Windows
CPU on 2026-12-03; see [training and evaluation](docs/training-and-evaluation.md#adult-results)
for provenance and abstention results.

| Split | Count | ROC-AUC | PR-AUC | Brier | ECE | DP gap | EO gap |
|---|---|---|---|---|---|---|---|
| Validation | 4737 | 0.906 | 0.769 | 0.100 | 0.007 | 0.188 | 0.142 |
| Test | 4905 | 0.900 | 0.753 | 0.107 | 0.018 | 0.179 | 0.104 |

The demographic parity and equalized odds gaps by `sex` are substantial; the
model is not fairness-mitigated (see `examples/fairness_mitigation.py`).

Synthetic-data model (manifest SHA-256 `b1e08109...f8a5b`, created 2026-12-02):

| Split | Count | ROC-AUC | PR-AUC | Brier | ECE | DP gap | EO gap |
|---|---|---|---|---|---|---|---|
| Validation | 14774 | 0.840 | 0.845 | 0.163 | 0.008 | 0.263 | 0.180 |
| Test | 14994 | 0.834 | 0.845 | 0.166 | 0.011 | 0.283 | 0.193 |

The fairness group here is the synthetic `category_id`, not a demographic attribute.

## Quick start

### Docker Compose

Requires a trained run under `artifacts/runs/` (see [training](docs/training-and-evaluation.md#training)).

```bash
cp .env.example .env          # set ML_RUN_NAME and the ML_*_KEY values
docker compose up --build -d
docker compose ps             # STATUS should become "healthy"
curl -fsS http://127.0.0.1:8000/health/live
curl -fsS http://127.0.0.1:8000/health/ready
```

### Local Python

Linux / macOS:

```bash
git clone https://github.com/Sudekobilay/trustworthy-ml-toolkit.git
cd trustworthy-ml-toolkit
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[ml,trees,dev,api,storage]"
python -m pytest -q
python examples/train_tabular.py   # synthetic demo model, written to artifacts/runs/tabular_*
export ML_RUN_DIR=artifacts/runs/<run>
export ML_TRACE_DB=$PWD/artifacts/traces/predictions.db
export ML_PREDICT_KEY=<random-key>
export ML_TRACE_READ_KEY=<another-random-key>
python -m uvicorn fastapi_boilerplate.app.main:create_app --factory --port 8000
```

Windows PowerShell:

```powershell
git clone https://github.com/Sudekobilay/trustworthy-ml-toolkit.git
cd trustworthy-ml-toolkit
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[ml,trees,dev,api,storage]"
python -m pytest -q
python examples/train_tabular.py
$env:ML_RUN_DIR = "artifacts/runs/<run>"
$env:ML_TRACE_DB = "$PWD/artifacts/traces/predictions.db"
$env:ML_PREDICT_KEY = "<random-key>"
$env:ML_TRACE_READ_KEY = "<another-random-key>"
python -m uvicorn fastapi_boilerplate.app.main:create_app --factory --port 8000
```

On machines without a GPU, install CPU-only PyTorch first with
`python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`.

### Call the API

```bash
curl -fsS http://127.0.0.1:8000/health/ready
curl -fsS -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" -H "X-Predict-Key: <random-key>" \
  -d @request.json
```

`request.json` holds `{"records": [...]}`; the record format depends on the
model (see [API request format](docs/api.md#request-format)).

## Architecture

The system is organized in four layers. Datasets, model runs and trust bundles
are each bound to a SHA-256 manifest, so every artifact passed between layers
can be verified.

```mermaid
flowchart TB
    subgraph data["Data layer"]
        direction LR
        src[("CSV / JSONL / Parquet")] --> ingest["Ingest<br/>schema contract, quality report"]
        ingest --> ds[("Versioned dataset<br/>Parquet parts + manifest")]
    end

    subgraph ml["Model layer"]
        direction LR
        train["Training<br/>logistic / tabular MLP"] --> run[("Run artifacts<br/>model, preprocessing, lineage")]
        run --> eval["Evaluation report<br/>metrics, slices, fairness"]
        run --> bundles["Trust bundles<br/>calibration, OOD, explanations"]
    end

    subgraph gov["Governance layer"]
        direction LR
        reg["Model registry<br/>append-only events"] --> gate{"Promotion gate"}
    end

    subgraph serve["Serving layer"]
        direction LR
        api["FastAPI service"] --> traces[("Prediction traces<br/>SQLite + Alembic")]
        traces --> mon["Drift and performance<br/>monitoring"]
    end

    ds --> train
    eval --> gate
    run --> reg
    gate -- "active model" --> api
    bundles --> api
```

| Package | Responsibility |
|---|---|
| `core_engine/data_pipeline` | Dataset schema, multi-file and incremental ingest, quality profiling, dataset manifest, record- and group-based splits |
| `core_engine/features` | Standardization, preprocessing bundle, prepared batches |
| `core_engine/ml_engine` | Models, training, evaluation report, calibration, abstention, Shapley and what-if, fairness and mitigation, robustness, drift, lineage, registry and promotion gate |
| `core_engine/security` | Integrity manifests, OOD detection (Mahalanobis, kNN), rate limiting |
| `core_engine/tracing` | Prediction trace store and database migrations |
| `fastapi_boilerplate/app` | HTTP API: settings, access keys, input contract, structured logging |
| `examples/` | Command-line tools for ingest, training, bundles and reports |
| `benchmarks/` | Reproducible performance benchmarks |
| `tests/` | Unit, integration and end-to-end tests |

### Life of a prediction request

1. The request body size is checked and the API key and rate limit are enforced.
2. The input is validated against the model's input contract.
3. The model returns a probability, which is calibrated if a calibration bundle is loaded.
4. The OOD detector scores the input and flags it if it is out of distribution.
5. A trust decision is made: `human_review` if the input is out of distribution,
   otherwise `reliable`, `uncertain` or `abstain` depending on how far the
   probability is from 0.5.
6. The trace, OOD result and trust decision are saved in a single transaction.

## Documentation

- [Data](docs/data.md): dataset contract, ingest, appends, schema inference, UCI Adult, lineage
- [Training and evaluation](docs/training-and-evaluation.md): training, evaluation report, full results, reliability scripts, registry and promotion gate
- [API](docs/api.md): running the API, endpoints, configuration, security and privacy, Docker, migrations
- [Benchmarks](docs/benchmarks.md): method and measured scalability results
- [Development](docs/development.md): installation extras, dependency pinning, testing and CI, design decisions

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
