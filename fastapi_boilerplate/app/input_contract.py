"""Request validation against the loaded model's dataset schema.

Models trained from an ingested dataset carry a :class:`DatasetSchema` in
their report. For those, records are free-form JSON objects validated here:
feature names, types, numeric ranges and category values all come from the
schema. Categorical values are given as in the source data (e.g. strings)
and encoded by the schema's category order; unknown values are rejected.

When the run carries a training-time imputation record, a ``null`` value
is replaced by the fitted value (median / unknown or most frequent
category) and the field name is reported in ``imputed``. Without the record
``null`` is rejected (422), as before. An absent field is always rejected.

Models without a schema (older runs) keep the fixed ``PredictionRecord``
request format; this module is not used for them.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, ValidationError

from core_engine.data_pipeline.schema import ColumnSpec, DatasetSchema


def validation_error(loc: Sequence[object], msg: str, value: object) -> dict:
    return {
        "type": "value_error",
        "loc": ("body", *loc),
        "msg": msg,
        "input": value,
    }


def parse_model(model: type[BaseModel], body: object) -> Any:
    """Validate like FastAPI does for a body parameter (same 422 format)."""
    try:
        return model.model_validate(body)
    except ValidationError as error:
        errors = []
        for item in error.errors(include_url=False):
            item = dict(item)
            item["loc"] = ("body", *item.get("loc", ()))
            item.pop("ctx", None)
            errors.append(item)
        raise RequestValidationError(errors) from None


@dataclass(frozen=True)
class EncodedRecords:
    numerical: np.ndarray  # float64 [n, d]
    categorical: np.ndarray  # int64 [n, k]
    stored: list[dict[str, dict[str, float | int]]]
    # Per record: names of features filled by imputation (request order).
    imputed: list[list[str]]


class SchemaContract:
    """Model input contract built from a DatasetSchema."""

    def __init__(
        self, schema: DatasetSchema, imputation: dict | None = None
    ) -> None:
        self.schema = schema
        self.imputation = imputation
        self.numerical: list[ColumnSpec] = list(schema.numerical_features)
        self.categorical: list[ColumnSpec] = list(schema.categorical_features)
        self.numerical_names = [c.name for c in self.numerical]
        self.categorical_names = [c.name for c in self.categorical]
        self.feature_names = {*self.numerical_names, *self.categorical_names}

    # Single values -------------------------------------------------------
    def numeric_value(self, spec: ColumnSpec, value: object, loc: tuple) -> float:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise RequestValidationError(
                [validation_error(loc, "Input should be a finite number", value)]
            )
        if spec.dtype == "int" and float(value) != int(value):
            raise RequestValidationError(
                [validation_error(loc, "Input should be an integer", value)]
            )
        if (spec.min is not None and value < spec.min) or (
            spec.max is not None and value > spec.max
        ):
            raise RequestValidationError(
                [
                    validation_error(
                        loc,
                        f"Value out of range [{spec.min}, {spec.max}]",
                        value,
                    )
                ]
            )
        return float(value)

    def category_code(self, spec: ColumnSpec, value: object, loc: tuple) -> int:
        try:
            return self.schema.encode_category(spec.name, value)
        except KeyError:
            raise RequestValidationError(
                [
                    validation_error(
                        loc,
                        f"Unknown category for {spec.name}",
                        value,
                    )
                ]
            ) from None

    # Records -------------------------------------------------------------
    def _fill(self, spec: ColumnSpec, value: object, loc: tuple) -> object:
        """Replace ``None`` by the fitted value, or reject it."""
        if value is not None:
            return value
        if self.imputation is None:
            raise RequestValidationError(
                [validation_error(loc, "Input should not be null", value)]
            )
        group = "numerical" if spec.role == "numerical" else "categorical"
        return self.imputation[group][spec.name]["value"]

    def encode_record(
        self, record: object, loc: tuple
    ) -> tuple[list[float], list[int]]:
        numerical, categorical, _ = self.encode_record_imputed(record, loc)
        return numerical, categorical

    def encode_record_imputed(
        self, record: object, loc: tuple
    ) -> tuple[list[float], list[int], list[str]]:
        if not isinstance(record, dict):
            raise RequestValidationError(
                [validation_error(loc, "Record should be an object", record)]
            )
        errors = [
            validation_error((*loc, name), "Field required", None)
            for name in [*self.numerical_names, *self.categorical_names]
            if name not in record
        ] + [
            validation_error((*loc, name), "Extra inputs are not permitted", None)
            for name in record
            if name not in self.feature_names
        ]
        if errors:
            raise RequestValidationError(errors)
        imputed = [
            name
            for name in [*self.numerical_names, *self.categorical_names]
            if record[name] is None
        ]
        numerical = [
            self.numeric_value(
                spec,
                self._fill(spec, record[spec.name], (*loc, spec.name)),
                (*loc, spec.name),
            )
            for spec in self.numerical
        ]
        categorical = [
            self.category_code(
                spec,
                self._fill(spec, record[spec.name], (*loc, spec.name)),
                (*loc, spec.name),
            )
            for spec in self.categorical
        ]
        return numerical, categorical, imputed

    def encode_records(
        self, records: Sequence[object], loc: tuple = ("records",)
    ) -> EncodedRecords:
        numerical, categorical, stored, imputed = [], [], [], []
        for index, record in enumerate(records):
            num, cat, filled = self.encode_record_imputed(record, (*loc, index))
            imputed.append(filled)
            numerical.append(num)
            categorical.append(cat)
            stored.append(
                {
                    "numerical": dict(zip(self.numerical_names, num, strict=True)),
                    "categorical": dict(
                        zip(self.categorical_names, cat, strict=True)
                    ),
                }
            )
        return EncodedRecords(
            numerical=np.asarray(numerical, dtype=np.float64).reshape(
                len(records), len(self.numerical_names)
            ),
            categorical=np.asarray(categorical, dtype=np.int64).reshape(
                len(records), len(self.categorical_names)
            ),
            stored=stored,
            imputed=imputed,
        )

    def what_if_rows(
        self, record: object, feature: str, values: Sequence[object]
    ) -> tuple[np.ndarray, np.ndarray, object]:
        """Rows: the original record first, then one row per trial value."""
        numerical, categorical, original, _ = self.what_if_rows_imputed(
            record, feature, values
        )
        return numerical, categorical, original

    def what_if_rows_imputed(
        self, record: object, feature: str, values: Sequence[object]
    ) -> tuple[np.ndarray, np.ndarray, object, list[str]]:
        """Like :meth:`what_if_rows`, plus the imputed feature names.

        An imputed original value is reported as the fitted value.
        """
        if feature not in self.feature_names:
            raise RequestValidationError(
                [validation_error(("feature",), "Unknown feature", feature)]
            )
        num, cat, imputed = self.encode_record_imputed(record, ("record",))
        numerical = np.repeat(
            np.asarray([num], dtype=np.float64), len(values) + 1, axis=0
        )
        categorical = np.repeat(
            np.asarray([cat], dtype=np.int64), len(values) + 1, axis=0
        )
        original = record[feature]  # type: ignore[index]
        if original is None and self.imputation is not None:
            group = "numerical" if feature in self.numerical_names else "categorical"
            original = self.imputation[group][feature]["value"]
        if feature in self.numerical_names:
            index = self.numerical_names.index(feature)
            spec = self.numerical[index]
            for row, value in enumerate(values, start=1):
                numerical[row, index] = self.numeric_value(
                    spec, value, ("values", row - 1)
                )
        else:
            index = self.categorical_names.index(feature)
            spec = self.categorical[index]
            for row, value in enumerate(values, start=1):
                categorical[row, index] = self.category_code(
                    spec, value, ("values", row - 1)
                )
        return numerical, categorical, original, imputed
