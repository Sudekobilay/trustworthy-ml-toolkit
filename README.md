# Trustworthy ML Toolkit

An open-source toolkit for building, explaining, securing,
and monitoring machine learning prediction services.

## Project status

Under active development.

## Implemented foundation

- Python package configuration
- Modular package structure
- Development tooling configuration

## Planned capabilities

- Validated tabular data pipelines
- Batch-based Parquet data access
- Model training and evaluation
- Explainability and fairness assessment
- Input reliability checks and model routing
- Prediction traceability
- Model monitoring and controlled retraining
- FastAPI backend template
- Flutter UI components

## Development installation

Run from the project root:

    python -m pip install -e ".[ml,dev]"

## Quality checks

    python -m pytest
    python -m ruff check .