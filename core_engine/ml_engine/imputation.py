"""Training-time fitted imputation for schema-trained runs.

Fitted on the ``train`` split only and stored in ``report.json`` under
``"imputation"`` (so ``integrity_manifest.json`` covers it). The API applies
the same values at predict, explain and what-if time when a request field is
``null``. Runs without this record keep rejecting missing values.

* numerical columns: train median
* categorical columns: an explicit unknown category when the schema has one
  (``__missing__``, ``?``, ``unknown``; case-insensitive), otherwise the most
  frequent train category (``most_frequent``)

Data quality checks at ingest are unchanged: training data still contains
no missing values; imputation only applies to serving requests.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

from core_engine.data_pipeline.schema import DatasetSchema

FORMAT_VERSION = 1
UNKNOWN_TOKENS = ("__missing__", "?", "unknown")


def _unknown_category(categories: list[Any]) -> Any | None:
    for token in UNKNOWN_TOKENS:
        for value in categories:
            if isinstance(value, str) and value.strip().lower() == token:
                return value
    return None


def fit_imputation(
    schema: DatasetSchema, batches: Iterable[Mapping[str, Any]]
) -> dict[str, object]:
    """Fit imputation values from train batches (``numerical``/``categorical``)."""
    numerical_specs = list(schema.numerical_features)
    categorical_specs = list(schema.categorical_features)
    numeric_parts: list[np.ndarray] = []
    counts = [
        np.zeros(len(spec.categories or ()), dtype=np.int64)
        for spec in categorical_specs
    ]
    rows = 0
    for batch in batches:
        numerical = np.asarray(batch["numerical"], dtype=np.float64)
        categorical = np.asarray(batch["categorical"], dtype=np.int64)
        rows += numerical.shape[0]
        numeric_parts.append(numerical)
        for column, spec_counts in enumerate(counts):
            spec_counts += np.bincount(
                categorical[:, column], minlength=spec_counts.size
            )[: spec_counts.size]
    if rows == 0:
        raise ValueError("Cannot fit imputation on an empty train split.")
    values = (
        np.concatenate(numeric_parts)
        if numeric_parts
        else np.zeros((0, len(numerical_specs)))
    )
    numerical = {
        spec.name: {
            "strategy": "median",
            "value": float(np.median(values[:, index])),
        }
        for index, spec in enumerate(numerical_specs)
    }
    categorical: dict[str, object] = {}
    for spec, spec_counts in zip(categorical_specs, counts, strict=True):
        categories = list(spec.categories or ())
        unknown = _unknown_category(categories)
        if unknown is not None:
            categorical[spec.name] = {"strategy": "explicit_category", "value": unknown}
        else:
            categorical[spec.name] = {
                "strategy": "most_frequent",
                "value": categories[int(np.argmax(spec_counts))],
            }
    return {
        "format_version": FORMAT_VERSION,
        "fit_split": "train",
        "train_rows": int(rows),
        "numerical": numerical,
        "categorical": categorical,
    }


def validate_imputation(
    record: object, schema: DatasetSchema | None
) -> dict[str, object] | None:
    """Return the record if it matches the schema; ``None`` when absent.

    A malformed record raises ``ValueError`` (fail closed).
    """
    if record is None:
        return None
    if schema is None or not isinstance(record, dict):
        raise ValueError("Imputation record requires a dataset schema.")
    if record.get("format_version") != FORMAT_VERSION:
        raise ValueError("Unsupported imputation record.")
    numerical = record.get("numerical")
    categorical = record.get("categorical")
    if not isinstance(numerical, dict) or not isinstance(categorical, dict):
        raise ValueError("Imputation record is malformed.")
    if set(numerical) != {s.name for s in schema.numerical_features} or set(
        categorical
    ) != {s.name for s in schema.categorical_features}:
        raise ValueError("Imputation record does not match the schema.")
    for spec in schema.numerical_features:
        value = numerical[spec.name].get("value")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not (
            np.isfinite(value)
        ):
            raise ValueError("Imputation value must be a finite number.")
    for spec in schema.categorical_features:
        if categorical[spec.name].get("value") not in (spec.categories or ()):
            raise ValueError("Imputation category is not in the schema.")
    return record
