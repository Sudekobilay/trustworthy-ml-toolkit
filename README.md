# Trustworthy ML Toolkit

A Python toolkit and FastAPI service for tabular ML predictions that can be
traced, explained and safely refused. Every prediction carries a trust decision,
an OOD check and the SHA-256 of the model that produced it.

Python 3.11+ · PyTorch · PyArrow · FastAPI · SQLite

## Highlights

- Typed dataset contract with quality reports, versioned multi-file datasets and lineage
- Evaluation reports bound to the model: ROC-AUC, PR-AUC, calibration, slices, fairness
- Per-prediction trust decision: `reliable`, `uncertain`, `abstain` or `human_review`
- OOD detection, calibration, Shapley explanations and what-if queries
- Prediction tracing, feedback, drift and performance monitoring
- Model registry with a promotion gate, Docker image and database migrations

## Results

UCI Adult, test split (4,905 records), run `tabular_4dlyd8bm`:

| ROC-AUC | PR-AUC | Brier | ECE | DP gap (sex) | EO gap (sex) |
|---|---|---|---|---|---|
| 0.900 | 0.753 | 0.107 | 0.018 | 0.179 | 0.104 |

The model is not fairness-mitigated. Validation, abstention and synthetic-data
results are in [training and evaluation](docs/training-and-evaluation.md#results).

## Quick start

With Docker (requires a trained run under `artifacts/runs/`):

```bash
cp .env.example .env    # set ML_RUN_NAME and the ML_*_KEY values
docker compose up --build -d
curl -fsS http://127.0.0.1:8000/health/ready
```

Local Python:

```bash
python -m pip install -e ".[ml,trees,dev,api,storage]"
python -m pytest -q
python examples/train_tabular.py    # synthetic demo model
```

Windows commands, API configuration and request format:
[development](docs/development.md#installation) and [API](docs/api.md).

## Web console

`frontend/` holds a React + TypeScript console for the API: status and capabilities,
schema-driven prediction, explanations and what-if, prediction logs with an evidence
chain, models, runs and monitoring. Start the API, then `cd frontend; npm ci; npm run dev`
and open http://localhost:5173. Keys are entered in Settings and kept in session storage
(local/demo use). See [web console](docs/frontend.md).

Static demo (sample traces, measured Adult metrics, no model server):
https://sudekobilay.github.io/trustworthy-ml-toolkit/

<table>
  <tr>
    <td width="32%"><a href="docs/images/ui-overview.png"><img src="docs/images/ui-overview.png" alt="Overview: API status, capabilities and test metrics" width="100%"></a><br>Overview</td>
    <td width="32%"><a href="docs/images/ui-history.png"><img src="docs/images/ui-history.png" alt="Prediction history with trust decisions" width="100%"></a><br>Prediction history</td>
    <td width="32%"><a href="docs/images/ui-models.png"><img src="docs/images/ui-models.png" alt="Models: measured Adult evaluation and abstention" width="100%"></a><br>Models</td>
  </tr>
</table>

## Architecture

```mermaid
flowchart LR
    subgraph offline["Offline: build and validate"]
        direction LR
        src[("Source files")] --> ingest["Ingest and<br/>quality checks"]
        ingest --> train["Training"]
        train --> eval["Evaluation<br/>and trust bundles"]
        eval --> gate{"Promotion<br/>gate"}
    end

    gate --> store[("Verified artifacts<br/>SHA-256 manifests")]

    subgraph online["Online: serve and monitor"]
        direction LR
        req["Request"] --> pred["Predict, calibrate,<br/>OOD check"]
        pred --> trust["Trust decision"]
        trust --> trace[("Prediction<br/>traces")]
        trace --> mon["Drift and<br/>performance"]
        fb["Feedback labels"] --> trace
    end

    store --> pred
```

| Package | Responsibility |
|---|---|
| `core_engine/data_pipeline` | Schema, ingest, quality profiling, dataset manifest, splits |
| `core_engine/features` | Standardization and preprocessing bundle |
| `core_engine/ml_engine` | Training, evaluation, calibration, fairness, explanations, lineage, registry |
| `core_engine/security` | Integrity manifests, OOD detection, rate limiting |
| `core_engine/tracing` | Prediction trace store and migrations |
| `fastapi_boilerplate/app` | HTTP API |
| `examples/`, `benchmarks/` | Command-line tools and performance benchmarks |

## Documentation

- [Data](docs/data.md): dataset contract, ingest, schema inference, UCI Adult, lineage
- [Training and evaluation](docs/training-and-evaluation.md): training, results, reliability scripts, registry
- [API](docs/api.md): endpoints, configuration, security, Docker, migrations
- [Benchmarks](docs/benchmarks.md): scalability measurements from 100K to 10M rows
- [Web console](docs/frontend.md): React frontend, setup, dev proxy, CORS
- [Development](docs/development.md): installation, testing, CI, design decisions, limitations

## Known limitations

- Rate limiting is per process; run one worker per container.
- `/explain` for Adult-sized models (>10 features) is a seeded sampled estimate.
- Imputation covers `null` request fields of new runs only; training data must be complete.
- Full list: [development](docs/development.md#known-limitations).

## License

MIT. See [LICENSE](LICENSE).
