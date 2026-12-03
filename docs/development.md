# Development

Installation details, dependency pinning, testing, CI and design decisions.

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

## Design decisions

- **Trees are compared but not served.** Loading pickled models allows arbitrary
  code execution.
- **Own Shapley code instead of the SHAP library.** With up to 10 original
  features exact values are affordable and easy to verify in tests; above that a
  seeded antithetic permutation estimate keeps the efficiency property, and the
  response names the method. Categorical columns are one player each.
- **Trust before accuracy.** The service may answer `abstain` or `human_review`;
  a refused prediction is better than a confident wrong one.
- **Validation for choices, test for reporting.** Calibration, OOD and fairness
  thresholds are fitted on validation and evaluated on test.

## Known limitations

- The prediction rate limit is an in-memory sliding window inside one process.
  It is not shared between Uvicorn workers, containers or replicas, and resets on
  restart (there is no Redis or other shared store). Run one worker per
  container (as the image does) or enforce limits at a gateway.
- The trace store is a single SQLite file: run one writer container per volume.
- `/explain` for models with more than 10 original features (e.g. Adult, 12)
  uses a seeded permutation estimate (64 orders), not exact Shapley values;
  the response says `method: permutation_shapley_interventional`. Contributions
  still sum exactly to prediction minus base value.
- Imputation applies only to serving requests of runs trained with this
  version (`null` fields); training data must still be complete, and imputed
  feature names are not stored in the trace database.
- `GET /runs` reads `report.json` of every run folder on each request; very
  large run folders make it slow.
