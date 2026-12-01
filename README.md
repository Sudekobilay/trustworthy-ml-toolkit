# Trustworthy ML Toolkit

An open-source toolkit for building, explaining, securing and monitoring
machine learning prediction services. The focus is not on a single high score,
but on predictions that can be traced, explained, questioned and safely refused.

## Project status

Under active development. The Python library and the FastAPI backend are
working and tested (308 tests). The Flutter UI has not been started.

## Architecture

```mermaid
flowchart LR
    data[("Parquet data")] --> train["Training<br/>logistic / MLP"]
    train --> run["Model artifacts<br/>+ integrity manifest"]
    data --> ood["OOD bundle"]
    data --> bg["Explanation background"]
    run --> reg["Model registry<br/>append-only"]
    reg -. "active model check" .-> api
    run --> api["FastAPI service"]
    ood --> api
    bg --> api
    api --> traces[("Prediction traces<br/>SQLite")]
    traces --> drift["Drift report<br/>read-only"]
```

**A single `/predict` request**

```mermaid
flowchart TD
    req["POST /predict"] --> auth["API key + rate limit"]
    auth --> val["Input validation"]
    val --> model["Model probability"]
    model --> oodc["OOD score and flag"]
    oodc --> trust["Trust decision<br/>reliable / uncertain / abstain / human_review"]
    trust --> save["Save trace, OOD result and trust<br/>in one transaction"]
    save --> resp["Response"]
```
## Implemented

**Data and training**
- Batch-based Parquet data access with reproducible train / validation / test splits
- Standardization learned on the training split only
- PyTorch models: logistic regression baseline and tabular MLP
- Model artifacts protected by an integrity manifest (SHA-256 of every file)

**Evaluation**
- Classification, ranking (ROC-AUC, PR-AUC) and reliability metrics
- Error analysis and calibration (Brier score, ECE)
- Comparison against a decision tree and a random forest (scikit-learn, in memory only)

**Explainability**
- Exact Shapley values (own implementation, not the SHAP library)
- What-if analysis

**Trust and safety**
- Out-of-distribution detection (Mahalanobis distance, quantile threshold)
- Abstention / trust policy: `reliable`, `uncertain`, `abstain`, `human_review`
- Group fairness metrics (demographic parity, equalized odds)

**Operations**
- Append-only model registry (register, promote, retire, rollback)
- Prediction traces in SQLite: model SHA-256, OOD result and trust decision
- Drift report: PSI of predicted probabilities and OOD scores, OOD flag rate

**API (FastAPI)**

| Method | Path | Notes |
|---|---|---|
| GET | `/health/live`, `/health/ready` | Liveness and readiness |
| GET | `/model/info` | Loaded model metadata |
| POST | `/predict` | Probabilities, OOD flag, trust status; every request is traced |
| POST | `/explain` | Exact Shapley values, up to 8 records |
| GET | `/predictions/{request_id}` | Stored trace (separate read key) |

## Results (validation split, synthetic data)

| Model | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|
| MLP (749 parameters) | 0.840 | 0.845 | 0.163 |
| Random forest | 0.838 | 0.842 | 0.164 |
| Decision tree | 0.821 | 0.813 | 0.172 |

- The logistic baseline (7 parameters) performs about as well as the MLP.
  All models reach the same ceiling, so the limit comes from the data, not the model.
- No overfitting: train and validation scores differ by about 0.01.
- Abstention: with margin 0.10, coverage is 82 % at 80.6 % accuracy;
  with margin 0.30, coverage is 44 % at 90 % accuracy.
- Fairness by category: demographic parity difference 0.263,
  equalized odds difference 0.180.

The dataset is synthetic. These numbers show how the toolkit works,
not how a real model would perform.

## Not yet implemented

- Flutter UI
- Fallback model routing
- Embedding + MLP and NCF models
- Controlled retraining
- Drift alerts and scheduling (the drift report needs real, varied traffic;
  with a few test requests its PSI values are not meaningful)

Tree models are intentionally not served: they gave no improvement, and
saving them with pickle would allow code execution when loading.

## Development installation

Requires Python 3.11 or newer. Run from the project root:

    python -m pip install -e ".[ml,trees,dev,api]"

## Running the API

Required environment variables: `ML_RUN_DIR`, `ML_TRACE_DB`,
`ML_PREDICT_KEY`, `ML_TRACE_READ_KEY` (the two keys must differ).
Optional: `ML_OOD_DIR`, `ML_EXPLAIN_DIR`, `ML_REGISTRY_PATH`
(if set, the server starts only with the model that is active in the registry).

    python -m uvicorn fastapi_boilerplate.app.main:create_app --factory --port 8000

Requests need the `X-Predict-Key` header; trace reads need `X-Trace-Read-Key`.

## Command-line tools

    python examples/model_registry.py list
    python examples/compare_trees.py --run-dir <run-dir>
    python examples/drift_report.py --run-dir <run-dir> --ood-dir <ood-dir> --db <traces.db>

## Quality checks

    python -m pytest -q
    python -m ruff check .

Both run automatically on GitHub Actions for Python 3.11 and 3.12.