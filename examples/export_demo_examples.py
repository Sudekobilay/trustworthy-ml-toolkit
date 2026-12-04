"""Export saved Predict-page examples for the static GitHub Pages demo.

Run this against the locally running API that serves the real Adult model.
It sends a few fixed Adult records to ``/predict``, ``/what-if`` and
``/explain``, adds ``/model/info`` and a timestamp, and writes the JSON that
the demo build loads (``frontend/src/demo/saved-examples.json``). Nothing is
computed or invented here: every number in the file is an API response.

    python examples/export_demo_examples.py --predict-key KEY --read-key KEY
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "frontend" / "src" / "demo" / "saved-examples.json"
SCHEMA_PATH = REPO_ROOT / "examples" / "adult_schema.json"
INPUT_ROLES = ("numerical", "categorical")
TIMEOUT_SECONDS = 120

# Rows from the public UCI Adult training file (adult.data), without the
# sensitive columns (race, sex) and the target (income), which are not inputs.
EXAMPLES: list[dict[str, Any]] = [
    {
        "id": "clerical-single",
        "title": "Age 39, state government, adm-clerical, never married",
        "record": {
            "age": 39,
            "workclass": "State-gov",
            "fnlwgt": 77516,
            "education": "Bachelors",
            "education_num": 13,
            "marital_status": "Never-married",
            "occupation": "Adm-clerical",
            "relationship": "Not-in-family",
            "capital_gain": 2174,
            "capital_loss": 0,
            "hours_per_week": 40,
            "native_country": "United-States",
        },
        "what_if": {"feature": "hours_per_week", "value": 60},
    },
    {
        "id": "self-employed-manager",
        "title": "Age 50, self-employed manager, married, 13 h/week",
        "record": {
            "age": 50,
            "workclass": "Self-emp-not-inc",
            "fnlwgt": 83311,
            "education": "Bachelors",
            "education_num": 13,
            "marital_status": "Married-civ-spouse",
            "occupation": "Exec-managerial",
            "relationship": "Husband",
            "capital_gain": 0,
            "capital_loss": 0,
            "hours_per_week": 13,
            "native_country": "United-States",
        },
        "what_if": {"feature": "hours_per_week", "value": 40},
    },
    {
        "id": "capital-gain",
        "title": "Age 52, self-employed (inc.), capital gain 15024",
        "record": {
            "age": 52,
            "workclass": "Self-emp-inc",
            "fnlwgt": 287927,
            "education": "HS-grad",
            "education_num": 9,
            "marital_status": "Married-civ-spouse",
            "occupation": "Exec-managerial",
            "relationship": "Wife",
            "capital_gain": 15024,
            "capital_loss": 0,
            "hours_per_week": 40,
            "native_country": "United-States",
        },
        "what_if": {"feature": "capital_gain", "value": 0},
    },
    {
        "id": "young-professional",
        "title": "Age 28, private sector, prof-specialty, born in Cuba",
        "record": {
            "age": 28,
            "workclass": "Private",
            "fnlwgt": 338409,
            "education": "Bachelors",
            "education_num": 13,
            "marital_status": "Married-civ-spouse",
            "occupation": "Prof-specialty",
            "relationship": "Wife",
            "capital_gain": 0,
            "capital_loss": 0,
            "hours_per_week": 40,
            "native_country": "Cuba",
        },
        "what_if": {"feature": "age", "value": 45},
    },
]


class ExportError(RuntimeError):
    """The API refused a request or returned something unexpected."""


def input_columns(schema_path: Path = SCHEMA_PATH) -> list[str]:
    """Model input columns: schema roles numerical and categorical only."""
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    return [c["name"] for c in schema["columns"] if c["role"] in INPUT_ROLES]


def check_examples(columns: list[str], schema_path: Path = SCHEMA_PATH) -> None:
    """Fail early if a fixed record does not match the Adult schema."""
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    by_name = {c["name"]: c for c in schema["columns"]}
    for example in EXAMPLES:
        record = example["record"]
        if sorted(record) != sorted(columns):
            raise ExportError(f"{example['id']}: record keys do not match the schema")
        for name, value in [*record.items(), (example["what_if"]["feature"],
                                              example["what_if"]["value"])]:
            column = by_name[name]
            if column["categories"] is not None and value not in column["categories"]:
                raise ExportError(f"{example['id']}: {name}={value!r} not a category")
            if column["min"] is not None and value < column["min"]:
                raise ExportError(f"{example['id']}: {name} below minimum")
            if column["max"] is not None and value > column["max"]:
                raise ExportError(f"{example['id']}: {name} above maximum")


def call(
    base_url: str,
    path: str,
    *,
    body: Any = None,
    headers: dict[str, str] | None = None,
) -> Any:
    """GET (no body) or POST JSON to the API and return the decoded response."""
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = Request(
        base_url.rstrip("/") + path,
        data=data,
        method="GET" if body is None else "POST",
        headers={
            "Accept": "application/json",
            **({"Content-Type": "application/json"} if body is not None else {}),
            **(headers or {}),
        },
    )
    try:
        with urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise ExportError(f"{path}: HTTP {error.code}: {detail}") from error
    except URLError as error:
        raise ExportError(f"{path}: cannot reach {base_url} ({error.reason})") from error


def export(base_url: str, predict_key: str, read_key: str) -> dict[str, Any]:
    """Query the API for every fixed example and return the demo document."""
    columns = input_columns()
    check_examples(columns)
    predict_headers = {"X-Predict-Key": predict_key}

    info = call(base_url, "/model/info", headers={"X-Trace-Read-Key": read_key})
    served = call(base_url, "/model/schema")
    served_names = sorted(f["name"] for f in served.get("fields", []))
    if served_names != sorted(columns):
        raise ExportError(
            "The served model schema does not match examples/adult_schema.json "
            f"inputs: {served_names}"
        )

    examples = []
    for example in EXAMPLES:
        record = example["record"]
        prediction = call(
            base_url, "/predict", body={"records": [record]}, headers=predict_headers
        )
        what_if = call(
            base_url,
            "/what-if",
            body={
                "record": record,
                "feature": example["what_if"]["feature"],
                "values": [example["what_if"]["value"]],
            },
            headers=predict_headers,
        )
        explanation = call(
            base_url, "/explain", body={"records": [record]}, headers=predict_headers
        )
        for name, response in (
            ("predict", prediction),
            ("what-if", what_if),
            ("explain", explanation),
        ):
            if response.get("artifact_id") != info.get("artifact_id"):
                raise ExportError(f"{example['id']}: /{name} answered from another model")
        examples.append(
            {
                "id": example["id"],
                "title": example["title"],
                "record": record,
                "prediction": prediction,
                "what_if": what_if,
                "explanation": explanation,
            }
        )

    return {
        "format_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": info,
        "examples": examples,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://127.0.0.1:8001")
    parser.add_argument("--predict-key", required=True)
    parser.add_argument("--read-key", required=True)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    try:
        document = export(args.base_url, args.predict_key, args.read_key)
    except ExportError as error:
        print(f"Export failed: {error}", file=sys.stderr)
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(document, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(
        f"Wrote {len(document['examples'])} examples from model "
        f"{document['model'].get('artifact_id')} to {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
