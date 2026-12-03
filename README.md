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

## Architecture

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
- [Development](docs/development.md): installation, testing, CI, design decisions, limitations

## Known limitations

- Rate limiting is per process; run one worker per container.
- `/explain` is not available for the Adult model (several categorical features).
- No missing-value imputation; nulls in non-nullable columns are rejected.
- Full list: [development](docs/development.md#known-limitations).

## License

MIT. See [LICENSE](LICENSE).
