"""examples/export_demo_examples.py: offline, with a fake API behind urlopen."""

import io
import json
import os
from pathlib import Path
from urllib.error import HTTPError

import pytest

from examples import export_demo_examples as exporter

ARTIFACT = "tabular_4dlyd8bm"


@pytest.fixture(autouse=True)
def no_ml_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """The script talks to an API only; no ML_* setting may leak in."""
    for name in list(os.environ):
        if name.startswith("ML_"):
            monkeypatch.delenv(name, raising=False)


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeApi:
    def __init__(self, artifact: str = ARTIFACT, fail: str | None = None):
        self.artifact = artifact
        self.fail = fail
        self.calls: list[tuple[str, str, dict, object]] = []

    def __call__(self, request, timeout=None):
        path = request.full_url.removeprefix("http://api.test")
        body = json.loads(request.data) if request.data else None
        headers = {k.lower(): v for k, v in request.header_items()}
        self.calls.append((request.get_method(), path, headers, body))
        if path == self.fail:
            raise HTTPError(request.full_url, 401, "no", None, io.BytesIO(b"bad key"))
        return FakeResponse(json.dumps(self.answer(path, body)).encode())

    def answer(self, path, body):
        if path == "/model/info":
            return {"artifact_id": ARTIFACT, "model_type": "tabular_mlp"}
        if path == "/model/schema":
            names = exporter.input_columns()
            return {"fields": [{"name": n} for n in names]}
        if path == "/predict":
            return {
                "request_id": "r1",
                "artifact_id": self.artifact,
                "probabilities": [0.25],
                "trust": {"statuses": ["uncertain"]},
                "ood": None,
            }
        if path == "/what-if":
            return {
                "artifact_id": self.artifact,
                "feature": body["feature"],
                "original_value": body["record"][body["feature"]],
                "original_probability": 0.25,
                "calibrated": True,
                "points": [{"value": body["values"][0], "probability": 0.4, "change": 0.15}],
            }
        if path == "/explain":
            return {
                "artifact_id": self.artifact,
                "base_value": 0.2,
                "background_sha256": "b" * 64,
                "explanations": [{"prediction": 0.25, "contributions": {"age": 0.05}}],
            }
        raise AssertionError(path)


def run(monkeypatch, api, tmp_path: Path) -> tuple[int, Path]:
    monkeypatch.setattr(exporter, "urlopen", api)
    out = tmp_path / "out" / "saved.json"
    code = exporter.main(
        [
            "--base-url", "http://api.test",
            "--predict-key", "pk",
            "--read-key", "rk",
            "--out", str(out),
        ]
    )
    return code, out


def test_fixed_records_use_only_model_inputs() -> None:
    columns = exporter.input_columns()
    assert not {"race", "sex", "income"} & set(columns)
    assert 3 <= len(exporter.EXAMPLES) <= 4
    exporter.check_examples(columns)
    for example in exporter.EXAMPLES:
        assert sorted(example["record"]) == sorted(columns)


def test_writes_api_responses_with_model_info(monkeypatch, tmp_path) -> None:
    api = FakeApi()
    code, out = run(monkeypatch, api, tmp_path)
    assert code == 0
    document = json.loads(out.read_text(encoding="utf-8"))
    assert document["model"]["artifact_id"] == ARTIFACT
    assert document["generated_at_utc"].endswith("+00:00")
    assert len(document["examples"]) == len(exporter.EXAMPLES)
    first = document["examples"][0]
    assert first["prediction"]["probabilities"] == [0.25]
    assert first["what_if"]["points"][0]["probability"] == 0.4
    assert first["explanation"]["explanations"][0]["contributions"] == {"age": 0.05}

    posts = [c for c in api.calls if c[0] == "POST"]
    assert {c[1] for c in posts} == {"/predict", "/what-if", "/explain"}
    assert all(c[2]["x-predict-key"] == "pk" for c in posts)
    what_if = next(c for c in posts if c[1] == "/what-if")
    assert len(what_if[3]["values"]) == 1
    info = next(c for c in api.calls if c[1] == "/model/info")
    assert info[2]["x-trace-read-key"] == "rk"


def test_http_error_fails_without_writing(monkeypatch, tmp_path, capsys) -> None:
    code, out = run(monkeypatch, FakeApi(fail="/predict"), tmp_path)
    assert code == 1
    assert not out.exists()
    assert "HTTP 401" in capsys.readouterr().err


def test_refuses_responses_from_another_model(monkeypatch, tmp_path) -> None:
    code, out = run(monkeypatch, FakeApi(artifact="other"), tmp_path)
    assert code == 1
    assert not out.exists()
