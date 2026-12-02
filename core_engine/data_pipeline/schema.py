"""Tabular dataset contract: column roles, types, ranges and category encodings."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

ROLES = ("numerical", "categorical", "target", "id", "sensitive")
DTYPES = ("float", "int", "string", "bool")
POLICIES = ("reject", "drop")
SCHEMA_FORMAT_VERSION = 1

_COLUMN_KEYS = {"name", "role", "dtype", "nullable", "min", "max", "categories"}
_SCHEMA_KEYS = {
    "format_version",
    "name",
    "version",
    "columns",
    "positive_label",
    "invalid_row_policy",
}


class SchemaError(ValueError):
    """Raised when a dataset schema is invalid."""


def _is_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _category_ok(value: object, dtype: str) -> bool:
    if dtype == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if dtype == "string":
        return isinstance(value, str)
    if dtype == "bool":
        return isinstance(value, bool)
    return False


@dataclass(frozen=True)
class ColumnSpec:
    """One column of the contract.

    For categorical/sensitive columns the position in ``categories`` is the
    integer encoding written to Parquet.
    """

    name: str
    role: str
    dtype: str
    nullable: bool = False
    min: float | None = None
    max: float | None = None
    categories: tuple[object, ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise SchemaError("Column name must be a non-empty string.")
        if self.role not in ROLES:
            raise SchemaError(f"{self.name}: invalid role {self.role!r}.")
        if self.dtype not in DTYPES:
            raise SchemaError(f"{self.name}: invalid dtype {self.dtype!r}.")
        if not isinstance(self.nullable, bool):
            raise SchemaError(f"{self.name}: nullable must be bool.")
        if self.categories is not None and not isinstance(self.categories, tuple):
            object.__setattr__(self, "categories", tuple(self.categories))

        for bound in ("min", "max"):
            value = getattr(self, bound)
            if value is None:
                continue
            if self.role != "numerical" or self.dtype not in ("float", "int"):
                raise SchemaError(f"{self.name}: {bound} only for numerical columns.")
            if not _is_number(value):
                raise SchemaError(f"{self.name}: {bound} must be a finite number.")
        if self.min is not None and self.max is not None and self.min > self.max:
            raise SchemaError(f"{self.name}: min must be <= max.")

        if self.role in ("categorical", "sensitive"):
            if self.dtype == "float":
                raise SchemaError(f"{self.name}: categories cannot be float.")
            cats = self.categories
            if not cats:
                raise SchemaError(f"{self.name}: categories must be non-empty.")
            if not all(_category_ok(c, self.dtype) for c in cats):
                raise SchemaError(f"{self.name}: categories must match dtype.")
            if len(set(cats)) != len(cats):
                raise SchemaError(f"{self.name}: categories must be unique.")
        elif self.categories is not None:
            raise SchemaError(f"{self.name}: categories only for categorical.")

        if self.role == "numerical" and self.dtype not in ("float", "int"):
            raise SchemaError(f"{self.name}: numerical must be float or int.")
        if self.role == "target" and self.nullable:
            raise SchemaError(f"{self.name}: target cannot be nullable.")
        if self.role == "id" and self.nullable:
            raise SchemaError(f"{self.name}: id cannot be nullable.")

    @property
    def is_encoded(self) -> bool:
        return self.role in ("categorical", "sensitive")

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "role": self.role,
            "dtype": self.dtype,
            "nullable": self.nullable,
            "min": self.min,
            "max": self.max,
            "categories": None if self.categories is None else list(self.categories),
        }

    @classmethod
    def from_dict(cls, data: object) -> ColumnSpec:
        if not isinstance(data, dict):
            raise SchemaError("Column must be a JSON object.")
        unknown = set(data) - _COLUMN_KEYS
        if unknown:
            raise SchemaError(f"Unknown column keys: {sorted(unknown)}")
        missing = {"name", "role", "dtype"} - set(data)
        if missing:
            raise SchemaError(f"Missing column keys: {sorted(missing)}")
        cats = data.get("categories")
        if cats is not None and not isinstance(cats, list):
            raise SchemaError("categories must be a list.")
        return cls(
            name=data["name"],
            role=data["role"],
            dtype=data["dtype"],
            nullable=data.get("nullable", False),
            min=data.get("min"),
            max=data.get("max"),
            categories=None if cats is None else tuple(cats),
        )


@dataclass(frozen=True)
class DatasetSchema:
    """Versioned dataset contract."""

    name: str
    version: int
    columns: tuple[ColumnSpec, ...]
    positive_label: object = 1
    invalid_row_policy: str = "reject"
    _by_name: dict[str, ColumnSpec] = field(
        init=False, repr=False, compare=False, hash=False
    )

    def __post_init__(self) -> None:
        if not isinstance(self.columns, tuple):
            object.__setattr__(self, "columns", tuple(self.columns))
        if (
            not isinstance(self.name, str)
            or not self.name
            or not all(ch.isalnum() or ch in "_-" for ch in self.name)
        ):
            raise SchemaError("Schema name must be non-empty [A-Za-z0-9_-].")
        if isinstance(self.version, bool) or not isinstance(self.version, int):
            raise SchemaError("version must be an integer.")
        if self.version < 1:
            raise SchemaError("version must be >= 1.")
        if self.invalid_row_policy not in POLICIES:
            raise SchemaError("invalid_row_policy must be 'reject' or 'drop'.")
        if not self.columns or not all(
            isinstance(c, ColumnSpec) for c in self.columns
        ):
            raise SchemaError("columns must be a non-empty list of ColumnSpec.")
        names = [c.name for c in self.columns]
        if len(set(names)) != len(names):
            raise SchemaError("Column names must be unique.")
        targets = [c for c in self.columns if c.role == "target"]
        if len(targets) != 1:
            raise SchemaError("Exactly one target column is required.")
        if not _category_ok(self.positive_label, targets[0].dtype) and not (
            targets[0].dtype == "float" and _is_number(self.positive_label)
        ):
            raise SchemaError("positive_label must match the target dtype.")
        object.__setattr__(self, "_by_name", {c.name: c for c in self.columns})

    # Accessors -----------------------------------------------------------
    @property
    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]

    def column(self, name: str) -> ColumnSpec:
        try:
            return self._by_name[name]
        except KeyError:
            raise KeyError(f"Unknown column: {name}") from None

    def _role(self, role: str) -> list[ColumnSpec]:
        return [c for c in self.columns if c.role == role]

    @property
    def numerical_features(self) -> list[ColumnSpec]:
        return self._role("numerical")

    @property
    def categorical_features(self) -> list[ColumnSpec]:
        return self._role("categorical")

    @property
    def sensitive_columns(self) -> list[ColumnSpec]:
        return self._role("sensitive")

    @property
    def target(self) -> ColumnSpec:
        return self._role("target")[0]

    @property
    def id_columns(self) -> list[ColumnSpec]:
        return self._role("id")

    def encode_category(self, column: str, value: object) -> int:
        spec = self.column(column)
        if not spec.is_encoded:
            raise SchemaError(f"{column} is not categorical/sensitive.")
        assert spec.categories is not None
        for index, category in enumerate(spec.categories):
            if type(category) is type(value) and category == value:
                return index
        raise KeyError(f"Unknown category for {column}: {value!r}")

    # Serialization -------------------------------------------------------
    def to_dict(self) -> dict[str, object]:
        return {
            "format_version": SCHEMA_FORMAT_VERSION,
            "name": self.name,
            "version": self.version,
            "columns": [c.to_dict() for c in self.columns],
            "positive_label": self.positive_label,
            "invalid_row_policy": self.invalid_row_policy,
        }

    def to_json(self) -> str:
        """Canonical JSON (sorted keys, no whitespace)."""
        return json.dumps(
            self.to_dict(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )

    @property
    def schema_sha256(self) -> str:
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, data: object) -> DatasetSchema:
        if not isinstance(data, dict):
            raise SchemaError("Schema must be a JSON object.")
        unknown = set(data) - _SCHEMA_KEYS
        if unknown:
            raise SchemaError(f"Unknown schema keys: {sorted(unknown)}")
        missing = {"name", "version", "columns", "positive_label"} - set(data)
        if missing:
            raise SchemaError(f"Missing schema keys: {sorted(missing)}")
        fmt = data.get("format_version", SCHEMA_FORMAT_VERSION)
        if fmt != SCHEMA_FORMAT_VERSION or isinstance(fmt, bool):
            raise SchemaError("Unsupported schema format_version.")
        if not isinstance(data["columns"], list):
            raise SchemaError("columns must be a list.")
        return cls(
            name=data["name"],
            version=data["version"],
            columns=tuple(ColumnSpec.from_dict(c) for c in data["columns"]),
            positive_label=data["positive_label"],
            invalid_row_policy=data.get("invalid_row_policy", "reject"),
        )

    @classmethod
    def from_json(cls, text: str) -> DatasetSchema:
        try:
            data = json.loads(text)
        except json.JSONDecodeError as error:
            raise SchemaError(f"Invalid schema JSON: {error}") from error
        return cls.from_dict(data)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.write_text(self.to_json() + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> DatasetSchema:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


def synthetic_schema() -> DatasetSchema:
    """Contract for ``parquet_builder.SYNTHETIC_SCHEMA`` (same column order)."""
    return DatasetSchema(
        name="synthetic",
        version=1,
        columns=(
            ColumnSpec("record_id", "id", "int"),
            ColumnSpec("feature_1", "numerical", "float"),
            ColumnSpec("feature_2", "numerical", "float"),
            # Generator: rng.integers(0, 4) -> index equals the value.
            ColumnSpec("category_id", "categorical", "int", categories=(0, 1, 2, 3)),
            ColumnSpec("target", "target", "int"),
        ),
        positive_label=1,
        invalid_row_policy="reject",
    )
